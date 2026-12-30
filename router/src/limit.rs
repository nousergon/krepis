//! Only this process remembers work in progress. A restart while a plan is closed ends its sessions:
//! their callers go on with their next model, as at any limit.

use axum::{
    Router,
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    middleware::{Next, from_fn_with_state},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::task::spawn_blocking;

struct Plan {
    opens_at: u64,
    until: u64,
    full: bool,
}

fn read(bytes: &[u8], name: &str) -> Option<Plan> {
    // As in the scan, refuse a field (including a plan name) that is there twice.
    serde_json::from_slice::<super::Json>(bytes).ok()?;
    let plans: Value = serde_json::from_slice(bytes).ok()?;
    let mut found = None;
    for (key, entry) in plans.as_object()? {
        if key.is_empty() || entry.as_object()?.len() != 3 {
            return None;
        }
        let plan = Plan {
            opens_at: entry["opens_at"].as_u64()?,
            until: entry["until"].as_u64()?,
            full: entry["full"].as_bool()?,
        };
        if key == name {
            found = Some(plan);
        }
    }
    found
}

#[derive(Hash, PartialEq, Eq)]
struct Work {
    plan: String,
    caller: String,
    session: Option<String>,
}

impl Work {
    fn from_headers(headers: &HeaderMap) -> Option<Self> {
        let header = |name: &str| headers.get(name)?.to_str().ok().filter(|s| !s.is_empty());
        let plan = headers.get("krepis-plan")?;
        if plan.is_empty() {
            return None;
        }
        Some(Self {
            plan: plan.to_str().unwrap_or_default().into(),
            caller: header("krepis-caller").unwrap_or_default().into(),
            session: header("x-claude-code-session-id")
                .or_else(|| header("session-id"))
                .map(String::from),
        })
    }

    fn refused(&self, reset: Option<u64>, why: &str) -> Response {
        fn name(text: &str) -> Option<&str> {
            let valid = text.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b));
            (valid && !text.is_empty() && text.len() <= 64).then_some(text)
        }
        println!(
            "{}",
            json!({"step": "limited", "caller": name(&self.caller), "plan": name(&self.plan), "why": why})
        );
        let (status, error, retry) = match reset {
            Some(at) => (
                StatusCode::TOO_MANY_REQUESTS,
                json!({"type": "usage_limit_reached", "message": "Claude AI usage limit reached", "resets_at": at}),
                "false",
            ),
            None => (
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"type": "api_error", "message": "the use of the plan can't be told"}),
                "true",
            ),
        };
        let mut answer = (
            status,
            [(CONTENT_TYPE.as_str(), "application/json"), ("x-should-retry", retry)],
            json!({"type": "error", "error": error}).to_string(),
        )
            .into_response();
        if let Some(at) = reset {
            let headers = answer.headers_mut();
            headers.insert(
                "anthropic-ratelimit-unified-status",
                HeaderValue::from_static("rejected"),
            );
            headers.insert("anthropic-ratelimit-unified-reset", at.into());
        }
        answer
    }
}

#[derive(Default)]
struct Sessions(HashMap<Work, u64>);

impl Sessions {
    fn check(&mut self, work: Work, plan: Option<Plan>, now: u64) -> Option<Response> {
        self.0.retain(|_, last| now.saturating_sub(*last) < 3600);
        let plan = plan.filter(|plan| now < plan.until);
        if let Some(plan) = plan.as_ref().filter(|plan| plan.full) {
            self.0.retain(|other, _| other.plan != work.plan);
            return Some(work.refused(Some(plan.opens_at), "full"));
        }
        if !self.0.contains_key(&work) {
            let Some(plan) = plan else {
                return Some(work.refused(None, "unknown"));
            };
            if now < plan.opens_at {
                return Some(work.refused(Some(plan.opens_at), "closed"));
            }
        }
        if work.session.is_some() {
            self.0.insert(work, now);
        }
        None
    }
}

struct Limits {
    path: PathBuf,
    sessions: Mutex<Sessions>,
}

async fn limit(State(limits): State<Arc<Limits>>, request: Request, next: Next) -> Response {
    let work = Work::from_headers(request.headers());
    let answer = next.run(request).await;
    let Some(work) = work.filter(|_| answer.status().is_success()) else {
        return answer;
    };
    spawn_blocking(move || {
        // Keep the read and the decision together so an older reading can't put back a dropped session.
        let mut sessions = limits.sessions.lock().unwrap();
        let plan = fs::read(&limits.path).ok().and_then(|bytes| read(&bytes, &work.plan));
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        sessions.check(work, plan, now)
    })
    .await
    .unwrap()
    .unwrap_or(answer)
}

pub fn layer(app: Router, path: PathBuf) -> Router {
    let limits = Limits {
        path,
        sessions: Mutex::default(),
    };
    app.layer(from_fn_with_state(Arc::new(limits), limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    async fn refused(answer: Option<Response>, reset: Option<u64>) {
        let answer = answer.unwrap();
        let headers = answer.headers();
        assert_eq!(headers[CONTENT_TYPE], "application/json");
        let error = if let Some(at) = reset {
            assert_eq!(answer.status(), 429);
            assert_eq!(headers["x-should-retry"], "false");
            assert_eq!(headers["anthropic-ratelimit-unified-status"], "rejected");
            assert_eq!(headers["anthropic-ratelimit-unified-reset"], at.to_string());
            json!({"type": "usage_limit_reached", "message": "Claude AI usage limit reached", "resets_at": at})
        } else {
            assert_eq!(answer.status(), 503);
            assert_eq!(headers["x-should-retry"], "true");
            json!({"type": "api_error", "message": "the use of the plan can't be told"})
        };
        let body = to_bytes(answer.into_body(), 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body, json!({"type": "error", "error": error}));
    }

    #[test]
    fn missing_or_empty_caller_does_not_stop_work_in_progress() {
        for caller in [None, Some(HeaderValue::from_static(""))] {
            let mut headers = HeaderMap::new();
            headers.insert("krepis-plan", HeaderValue::from_static("plan"));
            headers.insert("session-id", HeaderValue::from_static("busy"));
            if let Some(caller) = caller {
                headers.insert("krepis-caller", caller);
            }
            let mut sessions = Sessions::default();
            let work = || Work::from_headers(&headers).unwrap();
            let plan = |opens_at| Plan {
                opens_at,
                until: 6000,
                full: false,
            };
            assert!(sessions.check(work(), Some(plan(0)), 100).is_none());
            assert!(sessions.check(work(), Some(plan(5000)), 200).is_none());
            assert!(sessions.check(work(), None, 3700).is_none());
        }
    }

    #[tokio::test]
    async fn new_work_slips_through_or_work_in_progress_is_stopped() {
        let mut sessions = Sessions::default();
        let mut ask = |now, file: &str, caller: &str, session: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("krepis-plan", "plan".parse().unwrap());
            headers.insert("krepis-caller", caller.parse().unwrap());
            if !session.is_empty() {
                let header = if session == "busy" {
                    "x-claude-code-session-id"
                } else {
                    "session-id"
                };
                headers.insert(header, session.parse().unwrap());
            }
            let work = Work::from_headers(&headers).unwrap();
            let plan = read(file.as_bytes(), &work.plan);
            sessions.check(work, plan, now)
        };
        let open = r#"{"plan":{"opens_at":0,"until":6000,"full":false}}"#;
        let closed = r#"{"plan":{"opens_at":5000,"until":6000,"full":false}}"#;
        let full = r#"{"plan":{"opens_at":8000,"until":7000,"full":true}}"#;

        for broken in [
            "{",
            r#"{"plan":{"opens_at":0,"until":6000}}"#,
            r#"{"plan":null}"#,
            r#"{"plan":{"opens_at":0,"until":6000,"full":true,"full":false}}"#,
            r#"{"plan":{"opens_at":0,"until":6000,"full":false,"extra":1}}"#,
        ] {
            refused(ask(100, broken, "one", "busy"), None).await;
        }
        for session in ["busy", "idle", ""] {
            assert!(ask(100, open, "one", session).is_none());
        }
        assert!(ask(200, closed, "one", "busy").is_none());
        refused(ask(200, closed, "two", "busy"), Some(5000)).await;
        refused(ask(200, closed, "one", "new"), Some(5000)).await;
        refused(ask(200, closed, "one", ""), Some(5000)).await;
        refused(ask(3700, closed, "one", "idle"), Some(5000)).await;
        assert!(ask(3700, closed, "one", "busy").is_none());
        assert!(ask(5000, closed, "one", "new").is_none());
        refused(ask(6000, closed, "one", "another"), None).await;
        assert!(ask(6000, closed, "one", "new").is_none());
        assert!(ask(6000, "{", "one", "busy").is_none());
        refused(ask(6000, full, "one", "busy"), Some(8000)).await;
        refused(ask(6001, "{}", "one", "busy"), None).await;
        refused(ask(6001, "{}", "one", "new"), None).await;
    }
}
