//! agentgateway asks this program about each request before it leaves: 200 lets it go on, anything else is the caller's
//! answer. It refuses a request that holds a secret. If it doesn't answer, agentgateway refuses the request itself.

mod limit;

use anyhow::{Context, Result, ensure};
use axum::{
    Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    handler::Handler,
    http::{HeaderMap, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
};
use kingfisher_rules::{Confidence, Rules, RulesDatabase};
use kingfisher_scanner::{ScanControl, Scanner, get_builtin_rules};
use listenfd::ListenFd;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fmt::{self, Formatter},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{net::UnixListener, sync::Semaphore, task::spawn_blocking};
use tower::{ServiceBuilder, limit::ConcurrencyLimitLayer};
use tower_http::decompression::RequestDecompressionLayer;

const LARGEST_REQUEST: usize = 32 << 20;
const REQUESTS_IN_FLIGHT: usize = 8;
/// A list repeats its name for each of its texts, so the lines can be longer than the request.
const LONGEST_TEXT: usize = 2 * LARGEST_REQUEST;
/// agentgateway waits a little longer than this for an answer.
const LONGEST_SCAN: Duration = Duration::from_secs(20);
/// A scan takes a whole processor.
const PARALLEL_SCANS: usize = 2;
static SCANS: Semaphore = Semaphore::const_new(PARALLEL_SCANS);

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

/// What a text looks like, without a letter or a digit of it: a run of small letters is `a`, of capitals `A`, of
/// digits `0`. The signs that stand between a name and its value stay, each other sign is `*`.
fn shape(text: &[u8]) -> String {
    let mut out = Vec::from_iter(text.iter().map(|byte| match byte {
        b'a'..=b'z' => 'a',
        b'A'..=b'Z' => 'A',
        b'0'..=b'9' => '0',
        b' ' | b'=' | b':' | b',' | b'.' | b'-' | b'_' | b'/' | b'"' | b'\'' => char::from(*byte),
        _ => '*',
    }));
    out.dedup();
    out.into_iter().collect()
}

/// The version of the operator's instructions that the request carries. Only where instructions stand: a user, a file or a
/// tool can quote the line.
fn version(request: &Json) -> Option<&str> {
    fn items(value: &Json) -> &[Json] {
        match value {
            Json::List(list) => list,
            one => std::slice::from_ref(one),
        }
    }
    fn text(value: &Json) -> Option<&str> {
        match value {
            Json::Text(text) => Some(text),
            Json::Fields(fields) => fields.get("text").and_then(text),
            _ => None,
        }
    }
    let Json::Fields(fields) = request else {
        return None;
    };
    let top = ["system", "instructions"].iter().filter_map(|name| fields.get(*name));
    let lists = ["messages", "input"].iter().filter_map(|name| fields.get(*name));
    let messages = lists.flat_map(items).filter_map(|message| match message {
        Json::Fields(message) => match message.get("role") {
            Some(Json::Text(role)) if role == "system" || role == "developer" => message.get("content"),
            _ => None,
        },
        _ => None,
    });
    let texts = top.chain(messages).flat_map(items).filter_map(text);
    texts.flat_map(str::lines).find_map(|line| {
        line.strip_prefix("Instructions version: ")
            .filter(|digits| digits.len() == 12 && digits.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
    })
}

struct Found {
    /// The rules that found something, each with the shape of what it found and of the text before it: that tells a false alarm.
    rules: BTreeMap<String, String>,
    version: Option<String>,
}

fn found(scanner: &Scanner, body: &[u8]) -> Result<Found> {
    let request = serde_json::from_slice(body)?;
    let mut text = String::new();
    lines(&mut Vec::new(), &request, &mut text);
    ensure!(text.len() <= LONGEST_TEXT, "its lines are too long");
    let found = scanner.scan_bytes_with_control(
        text.as_bytes(),
        &ScanControl::default().with_deadline(Instant::now() + LONGEST_SCAN),
    )?;
    let visible = found.into_iter().filter(|found| found.rule().visible());
    let rules = visible
        .map(|found| {
            let at = found.location;
            let around = text.as_bytes().get(at.start_offset.saturating_sub(60)..at.end_offset);
            (found.rule_id, shape(around.unwrap_or_default()))
        })
        .collect();
    let version = version(&request).map(String::from);
    Ok(Found { rules, version })
}

async fn scan(scanner: Arc<Scanner>, body: Bytes) -> Result<Found> {
    let turn = SCANS.acquire().await?;
    spawn_blocking(move || {
        let _turn = turn; // until the scan is over, also when nobody waits for it any more
        found(&scanner, &body)
    })
    .await?
}

async fn judge(State(scanner): State<Arc<Scanner>>, headers: HeaderMap, body: Bytes) -> Response {
    if body.is_empty() {
        return StatusCode::OK.into_response(); // such as the question which models there are
    }
    let size = body.len();
    let (status, kind, why, shapes) = match scan(scanner, body).await {
        Ok(Found { rules, version }) if rules.is_empty() => {
            return match version {
                Some(version) => [("krepis-instructions", version)].into_response(), // agentgateway logs it
                None => StatusCode::OK.into_response(),
            };
        }
        Ok(Found { rules, .. }) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Vec::from_iter(rules.keys().map(String::as_str)).join(", "),
            Vec::from_iter(rules.into_values()),
        ),
        // Not why: an error can quote the request.
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "the request can't be scanned".into(),
            vec![],
        ),
    };
    // agentgateway sets it, and passes no header of the caller's own but the encoding. Anything but a name isn't written.
    let caller = headers.get("krepis-caller").and_then(|name| name.to_str().ok());
    let caller = caller.filter(|name| name.len() <= 20 && name.bytes().all(|byte| byte.is_ascii_lowercase()));
    println!(
        "{}",
        json!({"step": "refused", "status": status.as_u16(), "caller": caller, "bytes": size, "why": why, "shapes": shapes})
    );
    let answer = json!({"type": "error", "error": {"type": kind, "message": format!("secret scan: {why}")}});
    let retry = if status.is_client_error() { "false" } else { "true" };
    (
        status,
        [(CONTENT_TYPE.as_str(), "application/json"), ("x-should-retry", retry)],
        answer.to_string(),
    )
        .into_response()
}

fn scanner(ours: &Path) -> Result<Scanner> {
    let mut rules = get_builtin_rules(Some(Confidence::Medium))?;
    let ours = Rules::from_toml_file(ours, Confidence::Medium)?;
    // Kingfisher puts "custom." before each name in our file. A full name there replaces the built-in rule.
    for name in ours.rules.keys().filter_map(|name| name.strip_prefix("custom.")) {
        rules.rules.remove(name);
    }
    rules.update(ours);
    Ok(Scanner::new(Arc::new(RulesDatabase::from_rule_collection(rules)?)))
}

fn app(scanner: Scanner) -> Router {
    app_with_limit(scanner, REQUESTS_IN_FLIGHT)
}

fn app_with_limit(scanner: Scanner, requests: usize) -> Router {
    // Limit the service before axum clones it for "/" and the other paths, so they share one limit.
    Router::new().fallback_service(
        ServiceBuilder::new()
            .layer(ConcurrencyLimitLayer::new(requests))
            .layer(DefaultBodyLimit::max(LARGEST_REQUEST))
            .layer(RequestDecompressionLayer::new()) // Codex compresses what it sends on a plan
            .service(judge.with_state(Arc::new(scanner))),
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    std::panic::set_hook(Box::new(|_| eprintln!("a panic"))); // its words can quote a request
    let mut args = std::env::args_os().skip(1);
    let ours = args.next().context("name the file with our own rules")?;
    let scanner = scanner(Path::new(&ours))?;
    // In parts, so that the repository's own secret scan sees no key here.
    let secret = json!({"input": concat!("sk-ant-", "api03-", "plantedplantedplanted")}).to_string();
    ensure!(
        !found(&scanner, secret.as_bytes())?.rules.is_empty(),
        "the scan doesn't find a made-up secret"
    );
    let mut app = app(scanner);
    if let Some(plans) = args.next() {
        app = limit::layer(app, plans.into());
    }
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
        answer(app, body, encoding).await.status().as_u16()
    }

    async fn answer(app: &Router, body: impl Into<Body>, encoding: Option<&str>) -> Response {
        let request = Request::post("/v1/messages").header("content-type", "application/json");
        let request = encoding
            .into_iter()
            .fold(request, |request, name| request.header("content-encoding", name));
        app.clone().oneshot(request.body(body.into()).unwrap()).await.unwrap()
    }

    fn message(text: &str) -> Vec<u8> {
        json!({"model": "any", "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]})
            .to_string()
            .into()
    }

    #[tokio::test]
    async fn bodies_wait_before_they_are_read() {
        use futures_util::{poll, stream};
        use std::{convert::Infallible, pin::pin};

        let rules = Rules::from_toml_file(Path::new("rules.toml"), Confidence::Medium).unwrap();
        let scanner = Scanner::new(Arc::new(RulesDatabase::from_rule_collection(rules).unwrap()));
        let app = app_with_limit(scanner, 1);
        let turns = SCANS.acquire_many(PARALLEL_SCANS as u32).await.unwrap();
        let request = Request::post("/").body(Body::from("{}")).unwrap();
        let mut first = pin!(app.clone().oneshot(request));
        assert!(poll!(&mut first).is_pending());
        // A caller that gives up in the queue must leave the next turn free.
        assert!(poll!(pin!(status(&app, "", None))).is_pending());

        let (read, mut polled) = tokio::sync::oneshot::channel();
        let body = Body::from_stream(stream::once(async move {
            read.send(()).unwrap();
            Ok::<_, Infallible>(Bytes::from_static(b"{}"))
        }));
        let mut second = pin!(status(&app, body, None));
        assert!(poll!(&mut second).is_pending());
        assert!(poll!(&mut polled).is_pending());

        drop(turns);
        assert_eq!(first.await.unwrap().status(), 200);
        assert_eq!(second.await, 200);
        polled.await.unwrap();
    }

    // One test, since reading the rules takes most of a minute.
    #[tokio::test]
    async fn a_request_with_a_secret_leaves_or_a_clean_one_is_refused() {
        let app = app(scanner(Path::new("rules.toml")).unwrap());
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
        // An address with a random password, and the sort made up for tests.
        let address = |value: &str| message(&["postgres://user:", value, "@db.local/data"].concat());
        assert_eq!(status(&app, address("x7Kq2mZp9RtV"), None).await, 400);
        for value in ["pw", "hunter22", "{PASSWORD}", "${PASSWORD}"] {
            assert_eq!(status(&app, address(value), None).await, 200);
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
        // The version of the instructions, packed and behind the limit of a plan. A refused request names none.
        let told = |text: &str| {
            json!({"system": [{"type": "text", "text": format!("{}\nX", line("0123456789ab"))}], "input": text})
                .to_string()
        };
        let limited = limit::layer(app.clone(), "no-plans.json".into());
        let packed = zstd::encode_all(told("").as_bytes(), 0).unwrap();
        for (app, body, encoding) in [(&app, told("").into(), None), (&limited, packed, Some("zstd"))] {
            let answer = answer(app, body, encoding).await;
            assert_eq!(
                (answer.status().as_u16(), &answer.headers()["krepis-instructions"]),
                (200, &"0123456789ab".parse().unwrap())
            );
        }
        let refused = answer(&app, told(github), None).await;
        assert_eq!(
            (refused.status().as_u16(), refused.headers().get("krepis-instructions")),
            (400, None)
        );
        assert_eq!(
            answer(&app, message("X"), None)
                .await
                .headers()
                .get("krepis-instructions"),
            None
        );
        assert_eq!(status(&app, "not JSON", None).await, 503);
        assert_eq!(status(&app, "", None).await, 200);
    }

    fn line(digits: &str) -> String {
        ["Instructions version", digits].join(": ")
    }

    #[test]
    fn a_call_without_the_instructions_looks_like_one_with_them_or_the_reverse() {
        let good = line("0123456789ab");
        let of = |request: serde_json::Value| {
            let request: Json = serde_json::from_value(request).unwrap();
            version(&request).map(String::from)
        };
        let message = |role: &str, text: &str| json!({"role": role, "content": [{"type": "input_text", "text": text}]});
        for request in [
            json!({"system": [{"type": "text", "text": "You are X."}, {"type": "text", "text": format!("Y\n{good}\nZ")}], "messages": []}),
            json!({"system": good, "instructions": line("ffffffffffff")}),
            json!({"instructions": good}),
            json!({"input": [message("user", &line("ffffffffffff")), message("developer", &good)]}),
            json!({"messages": [{"role": "system", "content": good}]}),
        ] {
            assert_eq!(of(request.clone()).as_deref(), Some("0123456789ab"), "{request}");
        }
        for request in [
            json!({"input": good}),
            json!({"messages": [message("user", &good), message("assistant", &good)], "input": [message("tool", &good)]}),
            json!({"input": [{"type": "function_call_output", "output": good}], "metadata": {"system": good}}),
            json!({"system": [line("0123456789a"), line("0123456789abc"), line("0123456789AB"), format!(" {good}"), format!("{good} ")]}),
            json!([{"system": good}]),
        ] {
            assert_eq!(of(request.clone()), None, "{request}");
        }
    }

    #[test]
    fn a_secret_reaches_the_log() {
        let line = concat!("a-key.service: TO", "KEN=x7Kq2mZp9RtV+/4w!");
        assert_eq!(shape(line.as_bytes()), "a-a.a: A=a0Aa0aAa0AaA*/0a*");
    }
}
