//! Answers agentgateway, over Envoy's external processing protocol.

use crate::{
    fault::{Fault, Result, Told},
    scan::Scan,
};
use envoy_types::pb::envoy::{
    service::ext_proc::v3::{
        BodyResponse, HeadersResponse, ImmediateResponse, ProcessingRequest, ProcessingResponse,
        external_processor_server::ExternalProcessor, processing_request::Request as Asked,
        processing_response::Response as Answer,
    },
    r#type::v3::HttpStatus,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    io::Read,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{sync::Semaphore, task::spawn_blocking, time};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

pub const LARGEST_REQUEST: usize = 32 << 20;
/// Codex compresses what it sends on a ChatGPT plan. No JSON begins like this.
const ZSTD: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

pub struct Service {
    scan: Arc<Scan>,
    /// So many are scanned at once.
    turns: Arc<Semaphore>,
}

impl Service {
    /// Only once a first scan has worked. Later the program ends when one doesn't, so that its address stops answering.
    pub async fn start(scan: Arc<Scan>) -> Self {
        check(&scan).await;
        let checked = Arc::clone(&scan);
        tokio::spawn(async move {
            loop {
                time::sleep(Duration::from_secs(60)).await;
                check(&checked).await;
            }
        });
        let turns = Arc::new(Semaphore::new(2));
        Self { scan, turns }
    }
}

async fn check(scan: &Arc<Scan>) {
    let scan = Arc::clone(scan);
    let works = time::timeout(Duration::from_secs(300), spawn_blocking(move || finds_a_secret(&scan)));
    if !matches!(works.await, Ok(Ok(true))) {
        end("the scan of a made-up secret");
    }
}

fn finds_a_secret(scan: &Scan) -> bool {
    // In parts, so that the repository's own secret scan sees no key here.
    let secret = concat!("sk-ant-", "api03-", "plantedplantedplanted");
    let rules = scan.rules(json!({"input": format!("key {secret}")}).to_string().as_bytes());
    rules.is_ok_and(|rules| !rules.is_empty())
}

#[tonic::async_trait]
impl ExternalProcessor for Service {
    type ProcessStream = ReceiverStream<std::result::Result<ProcessingResponse, Status>>;

    async fn process(
        &self,
        request: Request<Streaming<ProcessingRequest>>,
    ) -> std::result::Result<Response<Self::ProcessStream>, Status> {
        let mut asked = request.into_inner();
        let (answers, stream) = tokio::sync::mpsc::channel(1);
        let (scan, turns) = (Arc::clone(&self.scan), Arc::clone(&self.turns));
        tokio::spawn(async move {
            while let Some(message) = asked.next().await {
                let Ok(message) = message else {
                    log("stream broken", json!({}));
                    break;
                };
                let answer = match message.request {
                    // A request without a body, such as for the model list, ends here: there is nothing to scan.
                    Some(Asked::RequestHeaders(_)) => Ok(Answer::RequestHeaders(HeadersResponse::default())),
                    Some(Asked::RequestBody(body)) => {
                        let _turn = turns.acquire().await;
                        let scan = Arc::clone(&scan);
                        let answer = spawn_blocking(move || answer(&scan, &body.body)).await;
                        Ok(answer.unwrap_or_else(|_| end("a scan")))
                    }
                    _ => Err(Status::unimplemented("only requests")),
                };
                let last = answer.is_err();
                let answer = answer.map(|answer| made(|r: &mut ProcessingResponse| r.response = Some(answer)));
                if answers.send(answer).await.is_err() || last {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }
}

/// The rules that find a secret in the request, which is JSON or JSON in zstd.
fn rules(scan: &Scan, body: &[u8]) -> Result<BTreeSet<String>> {
    if !body.starts_with(&ZSTD) {
        return scan.rules(body);
    }
    let mut plain = Vec::new();
    zstd::Decoder::new(body)
        .and_then(|from| from.take(LARGEST_REQUEST as u64 + 1).read_to_end(&mut plain))
        .told("the compressed body")?;
    if plain.len() > LARGEST_REQUEST {
        return Err(Fault::new("a request that is too long to scan"));
    }
    scan.rules(&plain)
}

fn answer(scan: &Scan, body: &[u8]) -> Answer {
    let start = Instant::now();
    let refused = match rules(scan, body) {
        Ok(rules) if rules.is_empty() => None,
        Ok(rules) => Some(format!("a secret, found by {}", Vec::from_iter(rules).join(", "))),
        Err(why) => Some(why.to_string()),
    };
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    log("scan", json!({"bytes": body.len(), "ms": ms, "refused": refused}));
    let Some(why) = refused else {
        return Answer::RequestBody(BodyResponse::default());
    };
    let error = json!({"error": {"type": "invalid_request_error", "message": format!("secret scan: {why}")}});
    Answer::ImmediateResponse(made(|r: &mut ImmediateResponse| {
        r.status = Some(made(|status: &mut HttpStatus| status.code = 400));
        r.body = error.to_string().into();
    }))
}

/// A message with some of its fields set. Their types can't be written as a literal outside their crate.
fn made<T: Default>(set: impl FnOnce(&mut T)) -> T {
    let mut message = T::default();
    set(&mut message);
    message
}

/// One line of JSON. It never holds a part of a request.
pub fn log(step: &str, mut facts: Value) {
    facts["step"] = step.into();
    println!("{facts}");
}

/// Ends the program after a failure that isn't the request's, because it can happen each time. So the address stops
/// answering, which the health check sees, and systemd starts it anew.
pub fn end(at: &str) -> ! {
    log("failed", json!({"at": at}));
    std::process::exit(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::tests::{SCAN, key};

    #[test]
    fn a_secret_refuses_a_request_also_when_it_is_compressed() {
        let asked = |text: &str| zstd::encode_all(json!({"input": text}).to_string().as_bytes(), 0).unwrap();
        assert_eq!(
            answer(&SCAN, &asked("words")),
            Answer::RequestBody(BodyResponse::default())
        );
        let too_long = zstd::encode_all(&*vec![b' '; LARGEST_REQUEST + 1], 0).unwrap();
        for body in [asked(&key()), [ZSTD.as_slice(), b"broken"].concat(), too_long] {
            let Answer::ImmediateResponse(refusal) = answer(&SCAN, &body) else {
                panic!("not refused");
            };
            assert_eq!(refusal.status.unwrap().code, 400);
            assert!(!String::from_utf8_lossy(&refusal.body).contains("planted"));
        }
    }
}
