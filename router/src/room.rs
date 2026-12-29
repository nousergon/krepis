//! Runs the scans: no more at once than the memory holds, each to its end, and one of its own every minute.

use crate::{
    fault::{Fault, Result, Told},
    scan::{Clean, Scan, weight},
    serve::end,
};
use std::{io::Read, sync::Arc, time::Duration};
use tokio::{
    sync::{Mutex, Semaphore},
    time::{sleep, timeout},
};

/// Of one request, and of the text of all that are scanned at once: a scan can need almost 30 times its size.
pub const LARGEST_REQUEST: usize = 32 << 20;
/// Of all that are here, with those that wait.
const HELD: usize = 4 * LARGEST_REQUEST;
/// The slowest request known takes 8 seconds alone.
const LONGEST: Duration = Duration::from_secs(300);
/// Codex compresses what it sends on a ChatGPT plan. No JSON begins like this.
const ZSTD: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

pub struct Room {
    scan: Arc<Scan>,
    /// Of the request that is decompressed and weighed.
    first: Mutex<()>,
    /// In bytes of the text to scan.
    scanning: Semaphore,
    /// In bytes of the requests.
    held: Semaphore,
}

/// The status that says it to the caller, and why.
pub type Refused = (i32, Fault);

impl Room {
    /// Only once a first scan has worked. Later the program ends when one doesn't, so that its address stops answering.
    pub async fn open(scan: Arc<Scan>) -> Arc<Self> {
        let room = Arc::new(Self {
            scan,
            first: Mutex::new(()),
            scanning: Semaphore::new(LARGEST_REQUEST),
            held: Semaphore::new(HELD),
        });
        room.check().await;
        let checked = Arc::clone(&room);
        tokio::spawn(async move {
            loop {
                sleep(Duration::from_secs(60)).await;
                checked.check().await;
            }
        });
        room
    }

    async fn check(&self) {
        if !self.finds_a_secret().await {
            end("the scan of a made-up secret");
        }
    }

    /// It doesn't wait for its turn, because others may rightly take long.
    async fn finds_a_secret(&self) -> bool {
        // In parts, so that the repository's own secret scan sees no key here.
        let secret = concat!("sk-ant-", "api03-", "plantedplantedplanted");
        let body = serde_json::json!({"input": format!("key {secret}")}).to_string();
        let clean = self.scanned(body.into_bytes()).await;
        clean.is_ok_and(|clean| !clean.rules.is_empty() && !String::from_utf8_lossy(&clean.body).contains(secret))
    }

    /// The request without its secrets, and never compressed.
    pub async fn clean(&self, body: Vec<u8>) -> std::result::Result<Clean, Refused> {
        // One at a time until it is counted, because a small one can become large.
        let first = self.first.lock().await;
        let weighed = tokio::task::spawn_blocking(move || weighed(body)).await;
        let weighed = weighed.unwrap_or_else(|_| end("weighing a request"));
        let (body, size, weight) = weighed.map_err(|why| (400, why))?;
        let Ok(_held) = self.held.try_acquire_many(size) else {
            return Err((503, Fault::new("too many large requests at once")));
        };
        drop(first);
        let _turn = self.scanning.acquire_many(weight).await;
        self.scanned(body).await.map_err(|why| (400, why))
    }

    async fn scanned(&self, body: Vec<u8>) -> Result<Clean> {
        let scan = Arc::clone(&self.scan);
        let clean = tokio::task::spawn_blocking(move || scan.clean(&body));
        match timeout(LONGEST, clean).await {
            Ok(Ok(clean)) => clean,
            _ => end("a scan without an end"),
        }
    }
}

/// The request as it reads, its size, and that of the text to scan.
fn weighed(mut body: Vec<u8>) -> Result<(Vec<u8>, u32, u32)> {
    if body.starts_with(&ZSTD) {
        body = decompressed(&body)?;
    }
    let weight = weight(&body)?.max(body.len());
    if weight > LARGEST_REQUEST {
        return Err(Fault::new("a request that is too long to scan"));
    }
    let size = u32::try_from(body.len()).told("the size")?;
    Ok((body, size, u32::try_from(weight).told("the size")?))
}

fn decompressed(body: &[u8]) -> Result<Vec<u8>> {
    let what = "the compressed body";
    let mut plain = Vec::new();
    zstd::Decoder::new(body)
        .and_then(|from| from.take(LARGEST_REQUEST as u64 + 1).read_to_end(&mut plain))
        .told(what)?;
    if plain.len() > LARGEST_REQUEST {
        return Err(Fault::new("a request that is too long to scan"));
    }
    Ok(plain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::tests::SCAN;
    use kingfisher_rules::RulesDatabase;

    #[tokio::test]
    async fn a_compressed_request_is_scanned_and_one_that_grows_too_large_refused() {
        let room = Room::open(Arc::clone(&SCAN)).await;
        let key = concat!("sk-ant-", "api03-", "anotheranotheranother");
        let body = format!(r#"{{"input":"use {key} now"}}"#);
        let small = zstd::encode_all(body.as_bytes(), 0).unwrap();
        let clean = room.clean(small).await.ok().unwrap().body;
        assert_eq!(clean, room.clean(body.into_bytes()).await.ok().unwrap().body);
        assert!(!String::from_utf8(clean).unwrap().contains(key));
        let large = zstd::encode_all(&vec![b' '; LARGEST_REQUEST + 1][..], 0).unwrap();
        // Many small values take much more memory than their text, and so do a few behind a long name.
        let dense = format!("[0{}]", ",0".repeat(LARGEST_REQUEST / 8)).into_bytes();
        let named = format!(r#"{{"{}":[0{}]}}"#, "n".repeat(900), ",0".repeat(LARGEST_REQUEST / 800)).into_bytes();
        for wrong in [large, dense, named, ZSTD.to_vec()] {
            assert_eq!(room.clean(wrong).await.err().unwrap().0, 400);
        }
    }

    #[tokio::test]
    async fn large_requests_wait_for_each_other_and_too_many_are_refused() {
        let room = Room::open(Arc::clone(&SCAN)).await;
        let clean = || timeout(Duration::from_secs(2), room.clean(br#"{"a":1}"#.to_vec()));
        let turn = room.scanning.acquire_many(LARGEST_REQUEST as u32).await.unwrap();
        assert!(clean().await.is_err());
        let held = room.held.acquire_many(HELD as u32).await.unwrap();
        assert_eq!(clean().await.unwrap().err().unwrap().0, 503);
        drop((turn, held));
        assert!(clean().await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn a_scan_that_finds_nothing_any_more_is_seen() {
        let mut rules = crate::rules::all().unwrap();
        rules.rules.retain(|id, _| id == "custom.github-pat");
        let blind = Scan::new(RulesDatabase::from_rule_collection(rules).unwrap());
        let room = |scan| Room {
            scan,
            first: Mutex::new(()),
            scanning: Semaphore::new(1),
            held: Semaphore::new(1),
        };
        assert!(!room(Arc::new(blind)).finds_a_secret().await);
        assert!(room(Arc::clone(&SCAN)).finds_a_secret().await);
    }
}
