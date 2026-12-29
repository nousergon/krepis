//! Answers agentgateway, over Envoy's external processing protocol.

use crate::scan::Scan;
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
use std::{sync::Arc, time::Instant};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

pub struct Service(Arc<Scan>);

impl Service {
    pub fn new(scan: Scan) -> Self {
        Self(Arc::new(scan))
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
        let scan = Arc::clone(&self.0);
        tokio::spawn(async move {
            while let Some(message) = asked.next().await {
                let Ok(message) = message else {
                    log("stream broken", serde_json::json!({}));
                    break;
                };
                let answer = match message.request {
                    Some(Asked::RequestHeaders(_)) => Ok(Answer::RequestHeaders(HeadersResponse::default())),
                    Some(Asked::RequestBody(body)) => {
                        let scan = Arc::clone(&scan);
                        let answer = tokio::task::spawn_blocking(move || cleaned(&scan, &body.body));
                        answer.await.map_err(|_| Status::internal("scan failed"))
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
