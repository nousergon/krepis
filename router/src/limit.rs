//! Whether a plan has room for a request. krepis.gateway_plans says for each plan how things stand, in a small file that is read for
//! each request. New work waits while a plan is closed, and a task that has begun goes on until the plan is full.

use crate::Json;
use axum::http::HeaderMap;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::{File, read},
    path::Path,
    time::Duration,
};

/// An older file says nothing: whoever writes it has stopped.
const FRESH: Duration = Duration::from_secs(15 * 60);

#[derive(Deserialize)]
struct Standing {
    /// None if it can't be told. Then nothing begins.
    open: Option<bool>,
    #[serde(default)]
    full: bool,
    /// When it opens again, in seconds since 1970.
    resets_at: Option<u64>,
}

#[derive(Debug, PartialEq)]
pub enum No {
    /// Until then, in seconds since 1970.
    Closed(u64),
    Unknown,
}

pub fn refuses(file: &Path, plan: &str, headers: &HeaderMap, request: &Json) -> Option<No> {
    let standing = standing(file, plan);
    let until = standing.as_ref().and_then(|now| now.resets_at).unwrap_or_default();
    match standing {
        Some(Standing { full: true, .. }) => Some(No::Closed(until)),
        Some(Standing { open: Some(true), .. }) => None,
        _ if !begins(headers, request) => None,
        Some(Standing { open: Some(false), .. }) => Some(No::Closed(until)),
        _ => Some(No::Unknown),
    }
}

fn standing(file: &Path, plan: &str) -> Option<Standing> {
    let age = File::open(file).ok()?.metadata().ok()?.modified().ok()?.elapsed();
    if age.is_ok_and(|age| age > FRESH) {
        return None;
    }
    let mut plans: BTreeMap<String, Standing> = serde_json::from_slice(&read(file).ok()?).ok()?;
    plans.remove(plan)
}

/// New work holds no answer of the model's yet, and its program doesn't call it a part of a task: a helper, or a conversation that it
/// has shortened. Tested with both programs in agent/krepis-agent.test.mjs. A program that says nothing begins with each first request.
fn begins(headers: &HeaderMap, request: &Json) -> bool {
    let says = |name| headers.get(name).and_then(|value| value.to_str().ok());
    let part = says("x-claude-code-request-class").is_some_and(|class| class != "main")
        || says("x-claude-code-context-compacted").is_some()
        || says("x-codex-window-id").is_some_and(|window| !window.ends_with(":0"));
    let Json::Fields(fields) = request else { return true };
    let turns = ["messages", "input"].iter().find_map(|name| match fields.get(*name) {
        Some(Json::List(turns)) => Some(turns),
        _ => None,
    });
    !part && !turns.is_some_and(|turns| turns.iter().any(answers))
}

fn answers(turn: &Json) -> bool {
    let Json::Fields(turn) = turn else { return false };
    let is = |field, value| matches!(turn.get(field), Some(Json::Text(text)) if text == value);
    let kinds = ["reasoning", "function_call", "custom_tool_call", "compaction"];
    is("role", "assistant") || kinds.into_iter().any(|kind| is("type", kind))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderName;
    use serde_json::json;
    use std::{fs::write, time::SystemTime};

    #[test]
    fn new_work_starts_on_a_closed_plan_or_a_running_task_stops() {
        let file = std::env::temp_dir().join(format!("plans-{}.json", std::process::id()));
        write(
            &file,
            json!({"free": {"open": true}, "closed": {"open": false, "resets_at": 9}, "unread": {"open": null},
                "full": {"open": false, "full": true, "resets_at": 9}})
            .to_string(),
        )
        .unwrap();
        let ask = |plan: &str, header: Option<(&'static str, &str)>, body: serde_json::Value| {
            let header = header.map(|(name, value)| (HeaderName::from_static(name), value.parse().unwrap()));
            let request = serde_json::from_value(body).unwrap();
            refuses(&file, plan, &HeaderMap::from_iter(header), &request)
        };
        let user = json!({"role": "user", "content": "assistant"});
        let new = json!({"messages": [user]});
        let closed = Some(No::Closed(9));
        assert_eq!(ask("free", None, new.clone()), None);
        assert_eq!(ask("closed", None, new.clone()), closed);
        assert_eq!(ask("closed", None, json!({"input": "a text"})), closed);
        assert_eq!(ask("unread", None, new.clone()), Some(No::Unknown));
        assert_eq!(ask("not in the file", None, new.clone()), Some(No::Unknown));
        // Begun, by what it holds or by what its program says.
        for turn in [
            json!({"role": "assistant", "content": "yes"}),
            json!({"type": "function_call"}),
            json!({"type": "compaction"}),
        ] {
            for list in ["messages", "input"] {
                let task = json!({list: [user, turn]});
                assert_eq!(ask("closed", None, task.clone()), None, "{turn}");
                assert_eq!(ask("unread", None, task.clone()), None, "{turn}");
                assert_eq!(ask("full", None, task), closed, "{turn}");
            }
        }
        for (name, value, answer) in [
            ("x-claude-code-request-class", "main", &closed),
            ("x-claude-code-request-class", "subagent", &None),
            ("x-claude-code-context-compacted", "auto", &None),
            ("x-codex-window-id", "019b:0", &closed),
            ("x-codex-window-id", "019b:1", &None),
        ] {
            assert_eq!(
                &ask("closed", Some((name, value)), new.clone()),
                answer,
                "{name}: {value}"
            );
        }
        // Its writer has stopped.
        let old = SystemTime::now() - 2 * FRESH;
        File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert_eq!(ask("free", None, new), Some(No::Unknown));
        std::fs::remove_file(file).unwrap();
    }
}
