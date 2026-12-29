//! Answers agentgateway, over Envoy's external processing protocol.

use crate::{
    fault::{Fault, Result, Told},
    scan::{Clean, Scan},
};
use envoy_types::pb::envoy::{
    config::core::v3::{HeaderValue, HeaderValueOption},
    service::ext_proc::v3::{
        BodyMutation, BodyResponse, CommonResponse, HeaderMutation, HeadersResponse, ImmediateResponse,
        ProcessingRequest, ProcessingResponse, body_mutation::Mutation, external_processor_server::ExternalProcessor,
        processing_request::Request as Asked, processing_response::Response as Answer,
    },
    r#type::v3::HttpStatus,
};
use serde_json::{Value, json};
use std::{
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
    let clean = scan.clean(json!({"input": format!("key {secret}")}).to_string().as_bytes());
    let body = clean.ok().and_then(|clean| clean.body);
    body.is_some_and(|body| !String::from_utf8_lossy(&body).contains(secret))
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

fn cleaned(scan: &Scan, body: &[u8]) -> Result<Clean> {
    if !body.starts_with(&ZSTD) {
        return scan.clean(body);
    }
    let mut plain = Vec::new();
    zstd::Decoder::new(body)
        .and_then(|from| from.take(LARGEST_REQUEST as u64 + 1).read_to_end(&mut plain))
        .told("the compressed body")?;
    if plain.len() > LARGEST_REQUEST {
        return Err(Fault::new("a request that is too long to scan"));
    }
    scan.clean(&plain)
}

fn answer(scan: &Scan, body: &[u8]) -> Answer {
    let start = Instant::now();
    let result = cleaned(scan, body);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let (rules, refused) = match &result {
        Ok(clean) => (json!(clean.rules), Value::Null),
        Err(why) => (Value::Null, why.to_string().into()),
    };
    log(
        "scan",
        json!({"bytes": body.len(), "ms": ms, "rules": rules, "refused": refused}),
    );
    match result {
        Ok(Clean { body: None, .. }) => Answer::RequestBody(BodyResponse::default()),
        Ok(Clean { body: Some(body), .. }) => Answer::RequestBody(made(|r: &mut BodyResponse| {
            r.response = Some(made(|r: &mut CommonResponse| {
                r.header_mutation = Some(made(|m: &mut HeaderMutation| {
                    m.remove_headers.push("content-encoding".into());
                    m.set_headers.push(made(|option: &mut HeaderValueOption| {
                        option.header = Some(made(|h: &mut HeaderValue| {
                            (h.key, h.raw_value) = ("content-length".into(), body.len().to_string().into())
                        }));
                    }));
                }));
                r.body_mutation = Some(made(|m: &mut BodyMutation| m.mutation = Some(Mutation::Body(body))));
            }));
        })),
        Err(why) => {
            let error = json!({"error": {"type": "invalid_request_error", "message": format!("secret scan: {why}")}});
            Answer::ImmediateResponse(made(|r: &mut ImmediateResponse| {
                r.status = Some(made(|status: &mut HttpStatus| status.code = 400));
                r.body = error.to_string().into();
            }))
        }
    }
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
    fn a_compressed_request_is_scanned_and_told_as_what_it_is_then() {
        let asked = |text: &str| {
            answer(
                &SCAN,
                &zstd::encode_all(json!({"input": text}).to_string().as_bytes(), 0).unwrap(),
            )
        };
        assert_eq!(asked("words"), Answer::RequestBody(BodyResponse::default()));
        let Answer::RequestBody(sent) = asked(&key()) else {
            panic!("no new body");
        };
        let sent = sent.response.unwrap();
        let Some(Mutation::Body(body)) = sent.body_mutation.unwrap().mutation else {
            panic!("no new body");
        };
        assert!(body.starts_with(b"{\"input\":\"[proxy-redacted:"));
        let headers = sent.header_mutation.unwrap();
        assert_eq!(headers.remove_headers, ["content-encoding"]);
        let length = headers.set_headers[0].header.as_ref().unwrap();
        assert_eq!(
            (&*length.key, &*length.raw_value),
            ("content-length", body.len().to_string().as_bytes())
        );
        for body in [
            &[ZSTD.as_slice(), b"broken"].concat(),
            &zstd::encode_all(&*vec![b' '; LARGEST_REQUEST + 1], 0).unwrap(),
        ] {
            assert!(matches!(answer(&SCAN, body), Answer::ImmediateResponse(_)));
        }
    }
}
