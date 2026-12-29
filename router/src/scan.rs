//! Takes the secrets out of a request, as `krepis.session_dlp.redact_request` does for LiteLLM: every value that is a text
//! is scanned with the name of its field, and what a rule calls a secret is replaced in all of them, until a scan finds
//! nothing. A request without a secret goes on as it came. One that can't be redacted this way is refused.

use crate::fault::{Fault, Result, Told};
use aho_corasick::AhoCorasick;
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{ScanAborted, ScanControl, Scanner, ScannerConfig};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    iter,
    ops::Range,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

/// The text to scan holds the name of its field before each value, which can make it longer than the request.
const LONGEST: usize = 64 << 20;
/// Each value takes memory beside its text.
const MOST_VALUES: usize = 1_000_000;
/// For the scans of one request. Hundreds of thousands of passwords in one take longer.
const LONGEST_TIME: Duration = Duration::from_secs(120);
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";

const IN_A_NAME: &str = "a secret in the name of a field";

/// What both routers follow.
#[derive(Deserialize)]
struct Redaction {
    attempts: usize,
    unchanged: HashSet<String>,
    mark: String,
    whole: String,
}

#[allow(clippy::expect_used)] // it is a part of the program, and its first scan reads it before it is ready
static REDACTION: LazyLock<Redaction> = LazyLock::new(|| {
    toml::from_str(include_str!("../../src/krepis/dlp_config/redaction.toml")).expect("redaction.toml")
});

pub struct Scan(Scanner);

pub struct Clean {
    /// None if the request can go on as it came.
    pub body: Option<Vec<u8>>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// A value that is a text.
struct Leaf<'a> {
    name: &'a str,
    text: &'a mut String,
    /// The provider refuses the request once this field changed.
    stays: bool,
    /// The arguments of a tool: an object that has to keep its fields.
    arguments: bool,
}

/// What one scan found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// The texts that go as a whole, wherever they are, because a finding isn't only in their text.
    whole: HashSet<String>,
}

impl Scan {
    pub fn new(rules: RulesDatabase) -> Self {
        let config = ScannerConfig {
            enable_dedup: false,
            ..Default::default()
        };
        Self(Scanner::with_config(Arc::new(rules), config))
    }

    /// An error says why the request must not be sent, and never holds a secret.
    pub fn clean(&self, body: &[u8]) -> Result<Clean> {
        let body = std::str::from_utf8(body).told("the body")?;
        let mut request = read(body)?;
        let limit = ScanControl::default().with_deadline(Instant::now() + LONGEST_TIME);
        let names: BTreeSet<_> = shape(&request).into_iter().map(|name| format!("{name}\n")).collect();
        let names = String::from_iter(names);
        if !self.secrets(&names, &limit)?.is_empty() {
            return Err(Fault::new(IN_A_NAME));
        }
        let mut leaves = Vec::new();
        collect(&mut request, &mut Vec::new(), &mut leaves);
        let (mut rules, mut marks) = (BTreeSet::new(), BTreeSet::new());
        for _ in 0..=REDACTION.attempts {
            let found = self.look(&leaves, &marks, &limit)?;
            if found.secrets.is_empty() {
                drop(leaves);
                let changed = !rules.is_empty();
                let body = changed.then(|| serde_json::to_vec(&request).told("the body"));
                return Ok(Clean {
                    body: body.transpose()?,
                    rules,
                });
            }
            rules.extend(found.secrets.values().cloned());
            take_out(found, &names, &mut leaves, &mut marks)?;
        }
        Err(Fault::new("a text that never scans clean"))
    }

    fn look(&self, leaves: &[Leaf], marks: &BTreeSet<String>, limit: &ScanControl) -> Result<Found> {
        // A mark can set off a rule again, but holds nothing of the request.
        let marks = AhoCorasick::new(marks).told("the marks")?;
        let blank = vec!["-"; marks.patterns_len()];
        // Each text once, as today, because one that repeats, such as a block's type, can tear a secret apart. And each time
        // that it is there, because it can belong to more than one, such as the line that a key begins with.
        let mut seen = HashSet::new();
        let once: Vec<_> = (0..leaves.len())
            .filter(|index| seen.insert((leaves[*index].name, &*leaves[*index].text)))
            .collect();
        let mut found = Found::default();
        for part in [once, (0..leaves.len()).collect()] {
            // All in one, because a secret can go on from one value into the next, such as a key whose lines are a list.
            let (mut all, mut begins, mut blanks) = (String::new(), Vec::new(), Vec::new());
            for index in &part {
                let Leaf { name, text, .. } = &leaves[*index];
                if all.len() + name.len() + text.len() > LONGEST {
                    return Err(Fault::new("a request that is too long to scan"));
                }
                begins.push(all.len());
                all += &format!("\"{name}\" = ");
                begins.push(all.len());
                marks.replace_all_with(text, &mut all, |mark, _, all| {
                    blanks.push(all.len());
                    all.push_str(blank[mark.pattern()]);
                    true
                });
                all.push('\n');
            }
            for (at, secret, rule) in self.secrets(&all, limit)? {
                // Even for a name and odd for its value.
                let place = |at: usize| begins.partition_point(|begin| *begin <= at) - 1;
                let (first, last) = (place(at.start), place(at.end - 1));
                if first == last && first % 2 == 0 {
                    return Err(Fault::new(IN_A_NAME));
                }
                // A secret that a rule decoded, or that has a mark in it, can't be found in the text to cut it out.
                let marked = blanks.get(blanks.partition_point(|blank| *blank < at.start));
                if first != last || all[at.clone()] != secret || marked.is_some_and(|blank| *blank < at.end) {
                    let touched = part[first / 2..=last / 2].iter();
                    found.whole.extend(touched.map(|index| leaves[*index].text.clone()));
                }
                found.secrets.insert(secret, rule);
            }
            if part.len() == leaves.len() {
                break;
            }
        }
        Ok(found)
    }

    /// Each with its place and its rule. Ends the program if the scanner fails, because then no request can be scanned.
    fn secrets(&self, text: &str, limit: &ScanControl) -> Result<Vec<(Range<usize>, String, String)>> {
        let findings = match self.0.scan_bytes_with_control(text.as_bytes(), limit) {
            Err(error) if error.is::<ScanAborted>() => {
                return Err(Fault::new("a request that takes too long to scan"));
            }
            findings => findings.unwrap_or_else(|_| crate::serve::end("the scanner")),
        };
        let visible = findings.into_iter().filter(|finding| finding.rule().visible());
        let placed = visible.map(|finding| {
            // The line's end around a secret is none of it, and can be one that `look` put there.
            let secret = finding.secret.trim_start_matches('\n');
            let start = finding.location.start_offset + finding.secret.len() - secret.len();
            let secret = secret.trim_end_matches('\n');
            (start..start + secret.len(), secret.to_owned(), finding.rule_id)
        });
        let real = |secret: &str, rule: &str| !secret.is_empty() && !(rule == GUESS && is_model_name(secret));
        Ok(placed.filter(|(_, secret, rule)| real(secret, rule)).collect())
    }
}

/// Every value that is a text, in order. An element of a list has the name of the list.
fn collect<'a>(value: &'a mut Value, path: &mut Vec<&'a str>, leaves: &mut Vec<Leaf<'a>>) {
    match value {
        Value::Object(fields) => {
            for (name, value) in fields {
                path.push(name);
                collect(value, path, leaves);
                path.pop();
            }
        }
        Value::Array(items) => {
            path.push("*");
            items.iter_mut().for_each(|item| collect(item, path, leaves));
            path.pop();
        }
        Value::String(text) if !text.is_empty() => leaves.push(Leaf {
            name: path.iter().rfind(|name| **name != "*").unwrap_or(&""),
            text,
            stays: REDACTION.unchanged.contains(&path.join("/")),
            arguments: path.last() == Some(&"arguments"),
        }),
        _ => {}
    }
}

/// Puts a mark in the place of each secret, in every text.
fn take_out(found: Found, names: &str, leaves: &mut [Leaf], marks: &mut BTreeSet<String>) -> Result<()> {
    let (secrets, rules): (Vec<_>, Vec<_>) = found.secrets.into_iter().unzip();
    let secrets = AhoCorasick::new(secrets).told("the secrets")?;
    if secrets.is_match(names) {
        return Err(Fault::new(IN_A_NAME));
    }
    for leaf in leaves {
        let new = if found.whole.contains(leaf.text) {
            marks.insert(REDACTION.whole.clone());
            REDACTION.whole.clone()
        } else {
            let mut cuts: Vec<(Range<usize>, usize)> = Vec::new();
            for one in secrets.find_overlapping_iter(&*leaf.text) {
                let (mut at, rule) = (one.range(), one.pattern().as_usize());
                // They come by their ends. Those that overlap are one, so that no part of a secret stays.
                while let Some((before, _)) = cuts.pop_if(|(before, _)| before.end > at.start) {
                    at.start = at.start.min(before.start);
                }
                cuts.push((at, rule));
            }
            if cuts.is_empty() {
                continue;
            }
            let (mut new, mut end) = (String::new(), 0);
            for (at, rule) in cuts {
                let length = at.len().to_string();
                let mark = REDACTION
                    .mark
                    .replace("{rule}", &rules[rule])
                    .replace("{length}", &length);
                new += &leaf.text[end..at.start];
                new += &mark;
                end = at.end;
                marks.insert(mark);
            }
            new + &leaf.text[end..]
        };
        if leaf.stays {
            return Err(Fault::new("a secret in a field that can't be changed"));
        }
        // A tool's arguments keep each field and each element: without its `dry_run`, the tool would do something else.
        if leaf.arguments && leaf.text.trim_start().starts_with(['{', '[']) {
            let (before, after) = (read(leaf.text), read(&new));
            if !matches!((&before, &after), (Ok(before), Ok(after)) if shape(before) == shape(after)) {
                return Err(Fault::new("a secret that can't be cut out of a tool's arguments"));
            }
        }
        *leaf.text = new;
    }
    Ok(())
}

/// The JSON, with every field and value of its text.
fn read(text: &str) -> Result<Value> {
    let (quotes, values) = count(text);
    if values > MOST_VALUES {
        return Err(Fault::new("a request with too many values"));
    }
    let json: Value = match serde_json::from_str(text) {
        Err(_) => serde_json::from_str(&without_half_signs(text)).told("the body")?,
        Ok(json) => json,
    };
    // Such as the first of two fields with one name: nothing may be sent that wasn't scanned.
    if count(&json.to_string()).0 != quotes {
        return Err(Fault::new("a field that is there twice or can't be read"));
    }
    Ok(json)
}

/// The quotes around the names and texts of a JSON text, and at least as many as its values: each stands at its begin, or
/// after one of these signs.
fn count(json: &str) -> (usize, usize) {
    let (mut quotes, mut values, mut inside, mut escaped) = (0, 1, false, false);
    for byte in json.bytes() {
        match byte {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => (quotes, inside) = (quotes + 1, !inside),
            b',' | b'[' | b'{' if !inside => values += 1,
            _ => {}
        }
    }
    (quotes, values)
}

/// The names of all fields, and a sign for each other value, in order.
fn shape(json: &Value) -> Vec<&str> {
    match json {
        Value::Object(fields) => {
            let fields = fields
                .iter()
                .flat_map(|(name, value)| iter::once(&**name).chain(shape(value)));
            iter::once("{").chain(fields).chain(["}"]).collect()
        }
        Value::Array(items) => iter::once("[")
            .chain(items.iter().flat_map(shape))
            .chain(["]"])
            .collect(),
        _ => vec!["."],
    }
}

/// The body with a sign for "unreadable" in the place of half an emoji, which a program leaves that cuts a text, and which
/// Rust's texts can't hold.
fn without_half_signs(body: &str) -> String {
    let (mut out, mut rest) = (String::new(), body);
    while let Some(at) = rest.find('\\') {
        out += &rest[..at];
        rest = &rest[at..];
        let unit = |at: usize| u16::from_str_radix(rest.get(at..at + 6)?.strip_prefix("\\u")?, 16).ok();
        let (half, length) = match (unit(0), unit(6)) {
            (Some(0xd800..=0xdbff), Some(0xdc00..=0xdfff)) => (false, 12),
            (Some(0xd800..=0xdfff), _) => (true, 6),
            _ => (false, 2),
        };
        let (sign, after) = rest.split_at_checked(length).unwrap_or((rest, ""));
        out += if half { "\\ufffd" } else { sign };
        rest = after;
    }
    out + rest
}

/// Such as claude-sonnet-4-6: a family, then only short words and numbers. The rule can take the field's name as well.
fn is_model_name(text: &str) -> bool {
    let mut parts = text.rsplit(['=', ':', ' ', '"']).next().unwrap_or("").split('-');
    let word = |part: &str| {
        part.len() <= 8
            && (part.bytes().all(|b| b.is_ascii_lowercase()) || part.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
    };
    matches!(parts.next(), Some("claude" | "gpt" | "gemini" | "deepseek")) && parts.all(word)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;

    // Compiled once. In parts, so that the repository's own secret scan sees no key here.
    pub static SCAN: LazyLock<Scan> =
        LazyLock::new(|| Scan::new(RulesDatabase::from_rule_collection(crate::rules::all().unwrap()).unwrap()));

    pub fn key() -> String {
        format!("sk-ant-{}-{}", "api03", "planted".repeat(3))
    }

    fn random(seed: usize) -> String {
        "q7Zp2Lx9Vb4Nc8Rt1Ky6Wm3Hd5"
            .chars()
            .cycle()
            .skip(seed)
            .step_by(5)
            .take(64)
            .collect()
    }

    fn sent(request: &Value) -> Result<Value> {
        let clean = SCAN.clean(request.to_string().as_bytes())?;
        Ok(clean
            .body
            .map_or_else(|| request.clone(), |body| serde_json::from_slice(&body).unwrap()))
    }

    #[test]
    fn a_secret_stays_in_no_text_and_the_words_around_it_do() {
        let request = json!({"system": format!("use {} now", key()), "max_tokens": 5, "seed": 0.10, "messages": [
            {"role": "user", "content": format!("line one\nkey {0} and {0}\nline three", key())},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"arguments": json!({"id": key()}).to_string()}}]}]});
        let out = sent(&request).unwrap();
        let mark = out["system"].as_str().unwrap().split(' ').nth(1).unwrap();
        assert!(mark.starts_with("[proxy-redacted:"));
        assert_eq!(out.to_string(), request.to_string().replace(&key(), mark));
        for (before, secret) in [
            (concat!("Ib", "Password = "), "madeup-pass-9"),
            ("db_password: ", concat!("q7Zp2Lx9Vb4N", "$winter42")),
            ("curl -u ", "a:b7Q"),
            // A mark of ours in the request hides nothing, and none sets off a rule for ever.
            ("db_password=", concat!("[proxy-redacted:q7Zp2Lx9", "Vb4N$winter42]")),
            ("a postgresql://app:", concat!("olNV9ds0Hq", "tO93L7@db:5432/orders")),
        ] {
            let out = sent(&json!({"input": format!("say {before}{secret} https://y")})).unwrap();
            let out = out["input"].as_str().unwrap();
            assert!(!out.contains(secret) && out.starts_with("say "), "{out}");
        }
        let field = json!({"input": [{"arguments": {"api_key": random(0), "path": "src/main.py"}}]});
        assert!(!sent(&field).unwrap().to_string().contains(&random(0)));
    }

    #[test]
    fn a_secret_that_goes_on_in_the_next_text_goes_as_a_whole() {
        let line = |part: &str| format!("-----{part} RSA PRIVATE KEY-----");
        let pem = |seed: usize| [line("BEGIN"), random(seed), random(seed + 1), line("END")];
        // Two that begin alike, and one with the same text between its parts more often than its rule allows.
        let curl = [
            concat!("curl https", "://example.org"),
            " ",
            " ",
            " ",
            " ",
            " ",
            " ",
            concat!("-u alice", ":q7Zpa9"),
        ];
        let out = sent(&json!({"input": ["before", pem(1), pem(3), curl, "after"], "copy": random(1)})).unwrap();
        let text = out.to_string();
        for gone in [
            line("BEGIN"),
            random(1),
            random(2),
            random(3),
            random(4),
            "q7Zpa9".into(),
        ] {
            assert!(!text.contains(&gone), "{text}");
        }
        assert_eq!(
            (&out["input"][0], &out["input"][4]),
            (&json!("before"), &json!("after"))
        );
    }

    #[test]
    fn a_request_without_a_secret_goes_on_as_it_came() {
        for body in [
            r#"{"temperature":0.10,"seed":18446744073709551617, "text":"a \"b\" \u00e9 {\"c\": [1, 2]}","a":null}"#,
            r#"{"input":"half of one \ud83d, \\ud83d, \ud83d\ude00"}"#,
            r#"{"input":"api key claude-credit-sonnet-4-6 (stream_broken), key claude-sonnet-5, api_key=gemini-3.5-flash"}"#,
        ] {
            assert!(SCAN.clean(body.as_bytes()).unwrap().body.is_none(), "{body}");
        }
    }

    #[test]
    fn no_part_of_a_secret_stays_where_findings_overlap() {
        let secrets = ["cdefgh", "abcdef", "xyxyxy"].map(|secret| (secret.to_owned(), "r".to_owned()));
        let mut texts = ["x abcdefgh y", "xyxyxyxy", "x abc y"].map(str::to_owned);
        let leaf = |text| Leaf {
            name: "",
            text,
            stays: false,
            arguments: false,
        };
        let mut leaves: Vec<_> = texts.iter_mut().map(leaf).collect();
        let found = Found {
            secrets: secrets.into(),
            ..Default::default()
        };
        take_out(found, "", &mut leaves, &mut BTreeSet::new()).unwrap();
        assert_eq!(
            texts,
            ["x [proxy-redacted:r:8chars] y", "[proxy-redacted:r:8chars]", "x abc y"]
        );
    }

    #[test]
    fn what_cannot_be_redacted_or_read_whole_is_refused() {
        let ends = concat!("IbPass", "word=hunter2-x");
        let eaten = format!(r#"{{"config":"{ends}","dry_run":true,"note":"safe mode"}}"#);
        for request in [
            json!({"previous_response_id": key()}),
            json!({"input": {key(): 1}}),
            json!({"input": [{"password": random(0)}, {random(0): 1}]}),
            json!({"input": [{"type": "reasoning", "encrypted_content": key()}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "signature": key()}]}]}),
            // The finding goes on to the note, and the tool would run without `dry_run`.
            json!({"input": [{"type": "function_call", "arguments": eaten}]}),
            json!({"input": [{"type": "function_call", "arguments": eaten.replace("config", "c\\ud800")}]}),
            json!({"input": [{"type": "function_call", "arguments": format!(r#"["{ends}","--dry-run","x"]"#)}]}),
        ] {
            assert!(!sent(&request).unwrap_err().to_string().contains("planted"));
        }
        for body in [
            format!(r#"{{"input": "{}", "input": "x"}}"#, key()),
            r#"{"\ud800": "a", "\ufffd": "b"}"#.into(),
            r#"{"input": {"$serde_json::private::Number": "123"}}"#.into(),
            r#"{"input": "a\uZZZZb"}"#.into(),
            format!("[1{}]", ",1".repeat(MOST_VALUES - 1)),
            json!({"n".repeat(1000): vec!["a"; 100_000]}).to_string(),
        ] {
            assert!(SCAN.clean(body.as_bytes()).is_err());
        }
        let over = ScanControl::default().with_deadline(Instant::now());
        assert!(SCAN.secrets("text", &over).is_err());
    }
}
