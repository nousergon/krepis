//! agentgateway asks this program about each request before it leaves: 200 lets it go on, anything else is the caller's
//! answer. It refuses a request that holds a secret, and new work on a plan that has no room. If it doesn't answer, agentgateway
//! refuses the request itself.

mod limit;

use anyhow::{Context, Result, ensure};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
};
use kingfisher_rules::{Confidence, Rules, RulesDatabase};
use kingfisher_scanner::{ScanControl, Scanner, get_builtin_rules};
use listenfd::ListenFd;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Formatter},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{net::UnixListener, sync::Semaphore, task::spawn_blocking};
use tower::ServiceBuilder;
use tower_http::decompression::RequestDecompressionLayer;

const LARGEST_REQUEST: usize = 32 << 20;
/// A list repeats its name for each of its texts, so the lines can be longer than the request.
const LONGEST_TEXT: usize = 2 * LARGEST_REQUEST;
/// agentgateway waits a little longer than this for an answer.
const LONGEST_SCAN: Duration = Duration::from_secs(20);
/// A scan takes a whole processor.
static SCANS: Semaphore = Semaphore::const_new(2);

/// JSON without a field that is there twice: programs differ in which of the two they read, so no scan could answer for it.
enum Json {
    Text(String),
    List(Vec<Json>),
    Fields(BTreeMap<String, Json>),
    Other,
}

struct Any;

impl<'de> Visitor<'de> for Any {
    type Value = Json;

    fn expecting(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.write_str("JSON")
    }
    fn visit_str<E>(self, text: &str) -> Result<Json, E> {
        Ok(Json::Text(text.into()))
    }
    fn visit_bool<E>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Other)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Json, E> {
        Ok(Json::Other)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Json, E> {
        Ok(Json::Other)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Json, E> {
        Ok(Json::Other)
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Other)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Json, A::Error> {
        let mut out = Vec::new();
        while let Some(value) = list.next_element()? {
            out.push(value);
        }
        Ok(Json::List(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<Json, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((name, value)) = fields.next_entry()? {
            if out.insert(name, value).is_some() {
                return Err(A::Error::custom("a field is there twice"));
            }
        }
        Ok(Json::Fields(out))
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        from.deserialize_any(Any)
    }
}

/// Where a request holds what only the model's maker can read, such as earlier thoughts: random text now and then looks like a
/// key. The path from the top, the `type` of the object there, and its field.
const SEALED: [(&[&str], &str, &str); 6] = [
    (&["input"], "reasoning", "encrypted_content"),
    (&["input"], "compaction", "encrypted_content"),
    (&["input", "content"], "encrypted_content", "encrypted_content"),
    (&["input", "output"], "encrypted_content", "encrypted_content"),
    (&["messages", "content"], "thinking", "signature"),
    (&["messages", "content"], "redacted_thinking", "data"),
];

/// Every text on a line of its own, behind the name of its field: that can tell that it is a secret.
fn lines<'a>(path: &mut Vec<&'a str>, value: &'a Json, out: &mut String) {
    if out.len() > LONGEST_TEXT {
        return; // `found` refuses it
    }
    let name = path.last().copied().unwrap_or("request");
    out.extend(["\n", name]);
    match value {
        Json::Text(text) => out.extend([" = ", text]),
        Json::List(list) => list.iter().for_each(|value| lines(path, value, out)),
        Json::Fields(fields) => {
            let is = |kind| matches!(fields.get("type"), Some(Json::Text(text)) if text == kind);
            let sealed = SEALED
                .iter()
                .find(|(at, kind, _)| path == at && is(kind))
                .map(|(.., field)| *field);
            // Only if it looks like it, too: no key is that long without a space or a line break.
            let hidden = |value: &Json| matches!(value, Json::Text(text) if text.len() >= 200 && !text.contains(char::is_whitespace));
            let open = fields
                .iter()
                .filter(|(name, value)| Some(name.as_str()) != sealed || !hidden(value));
            for (name, value) in open {
                path.push(name);
                lines(path, value, out);
                path.pop();
            }
        }
        Json::Other => {}
    }
}

fn found(scanner: &Scanner, request: &Json) -> Result<BTreeSet<String>> {
    let mut text = String::new();
    lines(&mut Vec::new(), request, &mut text);
    ensure!(text.len() <= LONGEST_TEXT, "its lines are too long");
    let found = scanner.scan_bytes_with_control(
        text.as_bytes(),
        &ScanControl::default().with_deadline(Instant::now() + LONGEST_SCAN),
    )?;
    let visible = found.into_iter().filter(|found| found.rule().visible());
    Ok(visible.map(|found| found.rule_id).collect())
}

struct Judge {
    scanner: Scanner,
    /// What krepis.gateway_plans writes. Without it no plan has a limit.
    plans: Option<PathBuf>,
}

enum Verdict {
    Clean,
    Secret(String),
    Full(limit::No),
}

async fn verdict(judge: Arc<Judge>, headers: HeaderMap, body: Bytes) -> Result<Verdict> {
    let turn = SCANS.acquire().await?;
    spawn_blocking(move || {
        let _turn = turn; // until the scan is over, also when nobody waits for it any more
        let request = serde_json::from_slice(&body)?;
        // agentgateway sets it for a request on a plan.
        let plan = headers
            .get("krepis-plan")
            .and_then(|plan| plan.to_str().ok())
            .filter(|plan| !plan.is_empty());
        if let (Some(plans), Some(plan)) = (&judge.plans, plan)
            && let Some(no) = limit::refuses(plans, plan, &headers, &request)
        {
            return Ok(Verdict::Full(no));
        }
        let rules = found(&judge.scanner, &request)?;
        Ok(if rules.is_empty() {
            Verdict::Clean
        } else {
            Verdict::Secret(Vec::from_iter(rules).join(", "))
        })
    })
    .await?
}

async fn judge(State(judge): State<Arc<Judge>>, headers: HeaderMap, body: Bytes) -> Response {
    if body.is_empty() {
        return StatusCode::OK.into_response(); // such as the question which models there are
    }
    let size = body.len();
    // agentgateway sets it, and passes on only the headers that its settings name. Anything but a name isn't written.
    let caller = headers.get("krepis-caller").and_then(|name| name.to_str().ok());
    let caller = caller.filter(|name| name.len() <= 20 && name.bytes().all(|byte| byte.is_ascii_lowercase()));
    let caller = caller.map(String::from);
    let mut until = 0;
    let (status, kind, why) = match verdict(judge, headers, body).await {
        Ok(Verdict::Clean) => return StatusCode::OK.into_response(),
        Ok(Verdict::Secret(rules)) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("secret scan: {rules}"),
        ),
        // The words and fields by which Claude Code, Codex and krepis know a plan at its limit.
        Ok(Verdict::Full(limit::No::Closed(at))) => {
            until = at;
            (
                StatusCode::TOO_MANY_REQUESTS,
                "usage_limit_reached",
                "Claude AI usage limit reached".into(),
            )
        }
        Ok(Verdict::Full(limit::No::Unknown)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "the use of the plan can't be told".into(),
        ),
        // Not why: an error can quote the request.
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "secret scan: the request can't be scanned".into(),
        ),
    };
    println!(
        "{}",
        json!({"step": "refused", "status": status.as_u16(), "caller": caller, "bytes": size, "why": why})
    );
    let mut error = json!({"type": kind, "message": why});
    let mut answer = HeaderMap::new();
    let retry = if status.is_client_error() { "false" } else { "true" };
    answer.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    answer.insert("x-should-retry", HeaderValue::from_static(retry));
    if until > 0 {
        error["resets_at"] = until.into();
        answer.insert(
            "anthropic-ratelimit-unified-status",
            HeaderValue::from_static("rejected"),
        );
        answer.insert("anthropic-ratelimit-unified-reset", until.into());
    }
    (status, answer, json!({"type": "error", "error": error}).to_string()).into_response()
}

fn scanner(ours: &Path) -> Result<Scanner> {
    let mut rules = get_builtin_rules(Some(Confidence::Medium))?;
    rules.update(Rules::from_toml_file(ours, Confidence::Medium)?);
    Ok(Scanner::new(Arc::new(RulesDatabase::from_rule_collection(rules)?)))
}

fn app(scanner: Scanner, plans: Option<PathBuf>) -> Router {
    Router::new()
        .fallback(judge)
        .with_state(Arc::new(Judge { scanner, plans }))
        .layer(
            ServiceBuilder::new()
                .layer(DefaultBodyLimit::max(LARGEST_REQUEST))
                .layer(RequestDecompressionLayer::new()), // Codex compresses what it sends on a plan
        )
}

#[tokio::main]
async fn main() -> Result<()> {
    std::panic::set_hook(Box::new(|_| eprintln!("a panic"))); // its words can quote a request
    let ours = std::env::args_os().nth(1).context("name the file with our own rules")?;
    let scanner = scanner(Path::new(&ours))?;
    // In parts, so that the repository's own secret scan sees no key here.
    let secret = Json::Text(concat!("sk-ant-", "api03-", "plantedplantedplanted").into());
    ensure!(
        !found(&scanner, &secret)?.is_empty(),
        "the scan doesn't find a made-up secret"
    );
    let app = app(scanner, std::env::args_os().nth(2).map(PathBuf::from));
    let socket = ListenFd::from_env()
        .take_unix_listener(0)?
        .context("start it with a systemd socket")?;
    socket.set_nonblocking(true)?;
    println!("{}", json!({"step": "ready"}));
    axum::serve(UnixListener::from_std(socket)?, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    async fn status(app: &Router, body: impl Into<Body>, encoding: Option<&str>) -> u16 {
        let request = Request::post("/v1/messages").header("content-type", "application/json");
        let request = encoding
            .into_iter()
            .fold(request, |request, name| request.header("content-encoding", name));
        app.clone()
            .oneshot(request.body(body.into()).unwrap())
            .await
            .unwrap()
            .status()
            .as_u16()
    }

    fn message(text: &str) -> Vec<u8> {
        json!({"model": "any", "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]})
            .to_string()
            .into()
    }

    // One test, since reading the rules takes most of a minute.
    #[tokio::test]
    async fn a_request_with_a_secret_leaves_or_a_clean_one_is_refused_or_a_limit_is_not_understood() {
        let plans = std::env::temp_dir().join(format!("plan-{}.json", std::process::id()));
        std::fs::write(&plans, r#"{"claude-plan": {"open": false, "resets_at": 1900000000}}"#).unwrap();
        let app = app(scanner(Path::new("rules.toml")).unwrap(), Some(plans.clone()));
        // Made up, and in parts for the repository's own scan: a rule of Kingfisher's, two of ours and the broad one.
        let github = concat!("ghp", "_wWPw5k4aXcaT4fNP0UcnZwJUVFk6LO0pINUx");
        let telegram = concat!("8123456789", ":AAHk3jLq9vXw2RzTn5YbUc7DfGe1MiOp4Ks");
        let stored = concat!(
            r#"{"Name": "/a/b", "Type": "SecureString", "Val"#,
            r#"ue": "blue-horse-9"}"#
        );
        let broad = concat!("export SOME_SERVICE_TO", "KEN=x7Kq2mZp9RtV4wYb8NcL");
        for secret in [github, telegram, stored, broad] {
            assert_eq!(
                status(&app, message(&format!("I ran it:\n{secret}\nand it failed")), None).await,
                400,
                "{secret}"
            );
        }
        // A password, and code that only handles one.
        let password = |value: &str| message(&["db_password", value].join(" = "));
        assert_eq!(status(&app, password(concat!("hunter2", "Vq9xL4mT")), None).await, 400);
        for code in [
            "secrets.token_urlsafe(32)",
            "config.smtp_password",
            "Optional[str]",
            "/example/db_password",
        ] {
            assert_eq!(status(&app, password(code), None).await, 200, "{code}");
        }
        // A secret as a name; a field that is there twice; a small request whose lines would fill the memory.
        let name = json!({"input": [{"arguments": {github: 1}}]}).to_string();
        let twice = format!(r#"{{"input": "{github}", "input": "clean"}}"#);
        // Each session that thinks sends its thoughts back. The same names elsewhere are open text.
        let thoughts = |text: &str| {
            json!({"input": [{"type": "reasoning", "encrypted_content": text}],
            "messages": [{"content": [{"type": "thinking", "thinking": "", "signature": text}]}]})
            .to_string()
        };
        let sealed = format!("{}+{github}/{}", "gAAAAAB".repeat(20), "Zq9".repeat(40));
        let open = json!({"messages": [{"content": [{"type": "tool_use",
            "input": {"type": "thinking", "signature": github, "encrypted_content": github}}]}]});
        let long = json!({"x".repeat(1 << 20): vec![(); 10_000]}).to_string();
        for (body, answer) in [
            (name, 400),
            (twice, 503),
            (long, 503),
            (thoughts(&sealed), 200),
            (thoughts(github), 400),
            (open.to_string(), 400),
        ] {
            assert_eq!(status(&app, body.clone(), None).await, answer, "{body:.200}");
        }
        // Codex names its session under a word such as key, and compresses.
        let session = concat!("019b6c1e-7d4a-", "7f31-9c52-3a8e6d0b1f47");
        let codex = json!({"prompt_cache_key": session, "input": "sort the list"});
        assert_eq!(status(&app, codex.to_string(), None).await, 200);
        let packed = zstd::encode_all(&message(github)[..], 0).unwrap();
        assert_eq!(status(&app, packed, Some("zstd")).await, 400);
        assert_eq!(status(&app, "not JSON", None).await, 503);
        assert_eq!(status(&app, "", None).await, 200);
        // A plan at its limit. In other words both programs would go on asking, or take it for a fault.
        let ask = |plan: &str| {
            Request::post("/")
                .header("krepis-plan", plan)
                .body(Body::from(message("hi")))
                .unwrap()
        };
        let answer = app.clone().oneshot(ask("claude-plan")).await.unwrap();
        let head = |name| answer.headers()[name].to_str().unwrap().to_string();
        assert_eq!(
            (answer.status().as_u16(), head("x-should-retry")),
            (429, "false".into())
        );
        assert_eq!(head("anthropic-ratelimit-unified-reset"), "1900000000");
        let body = axum::body::to_bytes(answer.into_body(), 1000).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "usage_limit_reached");
        assert_eq!(body["error"]["resets_at"], 1_900_000_000);
        // Paid by key.
        assert_eq!(app.oneshot(ask("")).await.unwrap().status(), 200);
        std::fs::remove_file(plans).unwrap();
    }
}
