//! Answers agentgateway, over Envoy's external processing protocol.

use crate::room::Room;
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
use tokio::sync::OwnedSemaphorePermit;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

pub struct Service(Arc<Room>);

impl Service {
    pub fn new(room: Arc<Room>) -> Self {
        Self(room)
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
        let room = Arc::clone(&self.0);
        tokio::spawn(async move {
            while let Some(message) = asked.next().await {
                let Ok(message) = message else {
                    log("stream broken", serde_json::json!({}));
                    break;
                };
                let mut held = None;
                let answer = match message.request {
                    Some(Asked::RequestHeaders(_)) => Ok(Answer::RequestHeaders(HeadersResponse::default())),
                    Some(Asked::RequestBody(body)) => Ok(cleaned(&room, body.body, &mut held).await),
                    _ => Err(Status::unimplemented("only requests")),
                };
                let last = answer.is_err();
                let answer = answer.map(|answer| made(|r: &mut ProcessingResponse| r.response = Some(answer)));
                // There is room for the next once this one has left.
                if answers.send(answer).await.is_err() || last || answers.reserve().await.is_err() {
                    break;
                }
                drop(held);
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }
}

async fn cleaned(room: &Room, body: Vec<u8>, held: &mut Option<OwnedSemaphorePermit>) -> Answer {
    let (start, bytes) = (Instant::now(), body.len());
    let result = match room.hold(bytes) {
        Ok(share) => room.clean(body, held.insert(share)).await,
        Err(why) => Err(why),
    };
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    match result {
        Ok(clean) => {
            log(
                "scan",
                json!({"bytes": bytes, "ms": ms, "rules": clean.rules, "refused": Value::Null}),
            );
            let length = clean.body.len().to_string();
            Answer::RequestBody(made(|r: &mut BodyResponse| {
                r.response = Some(made(|r: &mut CommonResponse| {
                    r.header_mutation = Some(made(|m: &mut HeaderMutation| {
                        m.remove_headers.push("content-encoding".into());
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
        Err((code, why)) => {
            log("scan", json!({"bytes": bytes, "ms": ms, "refused": why.to_string()}));
            let kind = if code < 500 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            let error = json!({"error": {"type": kind, "message": format!("secret scan: {why}")}});
            Answer::ImmediateResponse(made(|r: &mut ImmediateResponse| {
                r.status = Some(made(|status: &mut HttpStatus| status.code = code));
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
