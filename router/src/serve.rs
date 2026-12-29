//! Answers agentgateway, over Envoy's external processing protocol.

use crate::{
    fault::{self, Told},
    scan::Scan,
};
use envoy_types::pb::envoy::{
    config::core::v3::{HeaderValue, HeaderValueOption},
    extensions::filters::http::ext_proc::v3::{ProcessingMode, processing_mode::BodySendMode},
    service::ext_proc::v3::{
        BodyMutation, BodyResponse, CommonResponse, HeaderMutation, HeadersResponse, ImmediateResponse,
        ProcessingRequest, ProcessingResponse, body_mutation::Mutation, external_processor_server::ExternalProcessor,
        processing_request::Request as Asked, processing_response::Response as Answer,
    },
    r#type::v3::HttpStatus,
};
use serde_json::{Value, json};
use std::{sync::Arc, time::Instant};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

/// The probes read the same file.
const NO_CREDIT: &str = include_str!("../../src/krepis/out_of_credit.json");

pub struct Service {
    scan: Arc<Scan>,
    no_credit: Arc<[String]>,
}

impl Service {
    pub fn new(scan: Scan) -> fault::Result<Self> {
        Ok(Self {
            scan: Arc::new(scan),
            no_credit: no_credit()?,
        })
    }
}

#[tonic::async_trait]
impl ExternalProcessor for Service {
    type ProcessStream = ReceiverStream<Result<ProcessingResponse, Status>>;

    async fn process(
        &self,
        request: Request<Streaming<ProcessingRequest>>,
    ) -> Result<Response<Self::ProcessStream>, Status> {
        let mut asked = request.into_inner();
        let (answers, stream) = tokio::sync::mpsc::channel(1);
        let scan = Arc::clone(&self.scan);
        let no_credit = Arc::clone(&self.no_credit);
        tokio::spawn(async move {
            while let Some(Ok(message)) = asked.next().await {
                let mut look = false;
                let answer = match message.request {
                    Some(Asked::RequestHeaders(_)) => Ok(Answer::RequestHeaders(HeadersResponse::default())),
                    Some(Asked::RequestBody(body)) => {
                        let scan = Arc::clone(&scan);
                        // A scan that panics is an error here, and agentgateway then refuses the request.
                        tokio::task::spawn_blocking(move || cleaned(&scan, &body.body))
                            .await
                            .map_err(|_| Status::internal("scan failed"))
                    }
                    Some(Asked::ResponseHeaders(headers)) => {
                        // Only a refusal's body is read: reading holds an answer back, and most are streams.
                        look =
                            headers.headers.iter().flat_map(|all| &all.headers).any(|h| {
                                h.key == ":status" && (h.raw_value.starts_with(b"4") || h.value.starts_with('4'))
                            });
                        Ok(Answer::ResponseHeaders(HeadersResponse::default()))
                    }
                    Some(Asked::ResponseBody(body)) => Ok(refusal(&no_credit, &body.body)),
                    _ => Err(Status::unimplemented("no trailers")),
                };
                let last = answer.is_err();
                let answer = answer.map(|answer| {
                    made(|r: &mut ProcessingResponse| {
                        r.response = Some(answer);
                        r.mode_override = look.then(|| {
                            made(|mode: &mut ProcessingMode| mode.response_body_mode = BodySendMode::Buffered.into())
                        });
                    })
                });
                if answers.send(answer).await.is_err() || last {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }
}

fn cleaned(scan: &Scan, body: &[u8]) -> Answer {
    let start = Instant::now();
    let result = scan.clean(body);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    match result {
        Ok(clean) => {
            log(
                "scan",
                json!({"bytes": body.len(), "ms": ms, "rules": clean.rules, "refused": Value::Null}),
            );
            let length = clean.body.len().to_string();
            Answer::RequestBody(made(|r: &mut BodyResponse| {
                r.response = Some(made(|r: &mut CommonResponse| {
                    r.header_mutation = Some(made(|m: &mut HeaderMutation| {
                        m.set_headers.push(made(|option: &mut HeaderValueOption| {
                            option.header = Some(made(|h: &mut HeaderValue| {
                                (h.key, h.raw_value) = ("content-length".into(), length.into())
                            }));
                        }));
                    }));
                    r.body_mutation = Some(made(|m: &mut BodyMutation| {
                        m.mutation = Some(Mutation::Body(clean.body))
                    }));
                }));
            }))
        }
        Err(why) => {
            log(
                "scan",
                json!({"bytes": body.len(), "ms": ms, "refused": why.to_string()}),
            );
            let error = json!({"error": {"type": "invalid_request_error", "message": format!("secret scan: {why}")}});
            Answer::ImmediateResponse(made(|r: &mut ImmediateResponse| {
                r.status = Some(made(|status: &mut HttpStatus| status.code = 400));
                r.body = error.to_string().into();
            }))
        }
    }
}

/// How a provider says that the account is empty, with a status that reads as a fault of the request or its key.
fn no_credit() -> fault::Result<Arc<[String]>> {
    serde_json::from_str(NO_CREDIT).told("the phrases of an empty account")
}

/// An empty account always answers 402, so that a caller moves on to its next model.
fn refusal(no_credit: &[String], body: &[u8]) -> Answer {
    let text = String::from_utf8_lossy(body).to_lowercase();
    if !no_credit.iter().any(|phrase| text.contains(phrase.as_str())) {
        return Answer::ResponseBody(BodyResponse::default());
    }
    log("no_credit", json!({}));
    Answer::ImmediateResponse(made(|r: &mut ImmediateResponse| {
        r.status = Some(made(|status: &mut HttpStatus| status.code = 402));
        r.body = body.into();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_account_answers_402_and_another_refusal_stays() {
        let phrases = no_credit().unwrap();
        let empty = br#"{"error": {"message": "Your credit balance is too low."}}"#;
        let Answer::ImmediateResponse(answer) = refusal(&phrases, empty) else {
            panic!("the refusal stays as it was")
        };
        assert_eq!((answer.status.unwrap().code, &answer.body[..]), (402, &empty[..]));
        assert!(matches!(refusal(&phrases, b"slow down"), Answer::ResponseBody(_)));
    }
}
