//! Whether a plan has room for a request. krepis.gateway_plans says for each plan how things stand, in a small file that is read for
//! each request. A task may begin while a plan is open. Once let in it goes on while the plan is closed, until the plan is full.

use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{read, write},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

/// In seconds. A task that has asked for nothing in so long is over.
const OVER: u64 = 60 * 60;
/// By which Claude Code and Codex name a session. All parts of one task have the same.
const SESSION: [&str; 2] = ["x-claude-code-session-id", "session-id"];

/// Each time is in seconds since 1970.
#[derive(Deserialize)]
struct Standing {
    opens_at: u64,
    /// From then on this says nothing any more.
    until: u64,
    full: bool,
}

#[derive(Debug, PartialEq)]
enum No {
    /// It opens again then.
    Closed(u64),
    Unknown,
}

pub struct Limits {
    plans: PathBuf,
    /// The tasks that were let in and when each last asked, for after a restart.
    kept: PathBuf,
    tasks: Mutex<BTreeMap<String, u64>>,
}

impl Limits {
    pub fn new(plans: PathBuf, kept: PathBuf) -> Self {
        let tasks = read(&kept).ok().and_then(|text| serde_json::from_slice(&text).ok());
        let tasks = Mutex::new(tasks.unwrap_or_default());
        Self { plans, kept, tasks }
    }

    fn refuses(&self, plan: &str, caller: &str, headers: &HeaderMap, now: u64) -> Option<No> {
        let standing = self.standing(plan).filter(|standing| now < standing.until);
        if let Some(Standing {
            full: true, opens_at, ..
        }) = standing
        {
            return Some(No::Closed(opens_at));
        }
        let session = SESSION.iter().find_map(|name| headers.get(*name)?.to_str().ok());
        let task = session.map(|session| format!("{plan} {caller} {session}"));
        let mut tasks = self.tasks.lock().unwrap_or_else(|broken| broken.into_inner());
        tasks.retain(|_, asked| now < *asked + OVER);
        let asked = task.as_ref().and_then(|task| tasks.get(task).copied());
        match standing {
            _ if asked.is_some() => {}
            Some(Standing { opens_at, .. }) if opens_at <= now => {}
            Some(Standing { opens_at, .. }) => return Some(No::Closed(opens_at)),
            None => return Some(No::Unknown),
        }
        if let Some(task) = task
            && asked.is_none_or(|asked| asked + OVER / 10 < now)
        {
            tasks.insert(task, now);
            // Without it only a restart while the plan is closed ends the tasks.
            let _ = serde_json::to_vec(&*tasks).map(|text| write(&self.kept, text));
        }
        None
    }

    fn standing(&self, plan: &str) -> Option<Standing> {
        let mut plans: BTreeMap<String, Standing> = serde_json::from_slice(&read(&self.plans).ok()?).ok()?;
        plans.remove(plan)
    }
}

/// Before the scan. agentgateway sets both names; without a plan the call is paid by key.
pub async fn check(State(limits): State<Arc<Limits>>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let says = |name| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
    };
    let (plan, caller) = (says("krepis-plan"), says("krepis-caller"));
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |now| now.as_secs());
    let no = (!plan.is_empty()).then(|| limits.refuses(plan, caller, headers, now));
    let Some(no) = no.flatten() else {
        return next.run(request).await;
    };
    println!(
        "{}",
        json!({"step": "limited", "caller": caller, "plan": plan, "why": format!("{no:?}")})
    );
    // The words and fields by which Claude Code, Codex and krepis know a plan at its limit.
    let answer = |kind, why, at: Option<u64>| {
        let error = json!({"type": kind, "message": why, "resets_at": at.map_or(Value::Null, Value::from)});
        (
            [("content-type", "application/json")],
            json!({"type": "error", "error": error}).to_string(),
        )
    };
    match no {
        No::Closed(at) => {
            let limit = [
                ("anthropic-ratelimit-unified-status", "rejected".to_string()),
                ("anthropic-ratelimit-unified-reset", at.to_string()),
                ("x-should-retry", "false".to_string()),
            ];
            let answer = answer("usage_limit_reached", "Claude AI usage limit reached", Some(at));
            (StatusCode::TOO_MANY_REQUESTS, limit, answer).into_response()
        }
        No::Unknown => {
            let answer = answer("api_error", "the use of the plan can't be told", None);
            (StatusCode::SERVICE_UNAVAILABLE, [("x-should-retry", "true")], answer).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderName;

    #[test]
    fn a_task_begins_on_a_closed_plan_or_one_that_was_let_in_stops() {
        let folder = std::env::temp_dir().join(format!("limit-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (plans, kept) = (folder.join("plans.json"), folder.join("tasks.json"));
        let limits = || Limits::new(plans.clone(), kept.clone());
        let says = |text: &str| write(&plans, format!(r#"{{"plan": {text}}}"#)).unwrap();
        let ask = |limits: &Limits, now, header: &'static str, session: &str| {
            let headers = HeaderMap::from_iter([(HeaderName::from_static(header), session.parse().unwrap())]);
            limits.refuses("plan", "caller", &headers, now)
        };
        let (claude, codex, closed) = (SESSION[0], SESSION[1], Some(No::Closed(5000)));
        let first = limits();
        says(r#"{"opens_at": 0, "until": 9000, "full": false}"#);
        assert_eq!(ask(&first, 1000, claude, "a"), None);
        assert_eq!(ask(&first, 1000, codex, "b"), None);
        assert_eq!(ask(&first, 1000, "no-session", "c"), None);
        says(r#"{"opens_at": 5000, "until": 9000, "full": false}"#);
        assert_eq!(ask(&first, 4000, claude, "a"), None);
        assert_eq!(ask(&first, 4000, claude, "new"), closed);
        assert_eq!(ask(&first, 4000, "no-session", "c"), closed);
        assert_eq!(
            first.refuses("other", "caller", &HeaderMap::new(), 4000),
            Some(No::Unknown)
        );
        // After a restart. `b` has asked for nothing in an hour.
        let second = limits();
        assert_eq!(ask(&second, 4700, claude, "a"), None);
        assert_eq!(ask(&second, 4700, codex, "b"), closed);
        // The time that it named has come, before the file is written again.
        assert_eq!(ask(&second, 5000, codex, "b"), None);
        // The meter has stopped, or its week is over.
        assert_eq!(ask(&second, 9000, codex, "new"), Some(No::Unknown));
        says(r#"{"opens_at": 9500, "until": 9000, "full": true}"#);
        assert_eq!(ask(&second, 5001, codex, "b"), Some(No::Closed(9500)));
        let _ = std::fs::remove_dir_all(folder);
    }
}
