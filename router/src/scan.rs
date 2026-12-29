//! Finds the secrets in a request. It is scanned as it came, and never taken apart or changed: it goes on, or it is refused.

use crate::fault::{Fault, Result, Told, end};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{ScanAborted, ScanControl, Scanner, ScannerConfig};
use regex::Regex;
use serde::de::IgnoredAny;
use std::{
    collections::BTreeSet,
    rc::Rc,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

/// So is what is read of one that is compressed.
pub const LARGEST_REQUEST: usize = 32 << 20;
/// For one request, from its first sign to its last scan. Hundreds of thousands of passwords in one take longer.
const LONGEST_TIME: Duration = Duration::from_secs(120);
/// For the text with a name before each value. Only that can be longer than the request.
const LONGEST: usize = 64 << 20;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";
/// The fields whose texts a model reads. The rest are ids, kinds and names, which look like secrets next to each other.
const READ: [&str; 9] = [
    "text",
    "content",
    "input",
    "output",
    "arguments",
    "system",
    "instructions",
    "thinking",
    "reasoning_content",
];

pub struct Scan(Scanner);

impl Scan {
    pub fn new(rules: RulesDatabase) -> Self {
        let config = ScannerConfig {
            enable_dedup: false,
            ..Default::default()
        };
        Self(Scanner::with_config(Arc::new(rules), config))
    }

    /// Rules that find a secret in the request, none if there is none. An error says why it can't be scanned, and never holds a secret.
    pub fn rules(&self, body: &[u8]) -> Result<BTreeSet<String>> {
        let deadline = Instant::now() + LONGEST_TIME;
        if body.len() > LARGEST_REQUEST {
            return Err(Fault::new("a request that is too long to scan"));
        }
        let body = std::str::from_utf8(body).told("the body")?;
        let _: IgnoredAny = serde_json::from_str(body).told("the body")?;
        let texts = Texts::of(body, deadline)?;
        let limit = ScanControl::default().with_deadline(deadline);
        for text in [&texts.request, &texts.fields, &texts.lines] {
            let rules = self.found(text, &limit)?;
            if !rules.is_empty() {
                return Ok(rules); // it is refused, and thousands of secrets on one line take minutes
            }
        }
        Ok(BTreeSet::new())
    }

    /// Ends the program if the scanner fails, because then no request can be scanned.
    fn found(&self, text: &str, limit: &ScanControl) -> Result<BTreeSet<String>> {
        let findings = match self.0.scan_bytes_with_control(text.as_bytes(), limit) {
            Err(error) if error.is::<ScanAborted>() => {
                return Err(too_slow());
            }
            findings => findings.unwrap_or_else(|_| end("the scanner")),
        };
        let visible = findings.into_iter().filter(|finding| finding.rule().visible());
        let real = visible.filter(|finding| !(finding.rule_id == GUESS && is_model_name(&finding.secret)));
        Ok(real.map(|finding| finding.rule_id).collect())
    }
}

fn too_slow() -> Fault {
    Fault::new("a request that takes too long to scan")
}

/// Today's scan, which goes with LiteLLM. What isn't scanned stands there alone until then.
const TODAY: &str = include_str!("../../src/krepis/session_dlp.py");

/// An image or a model's encrypted thoughts, which general rules take for a secret and which take most of a scan's time, and
/// an id in the form of a UUID, such as a session's.
static NO_SECRET: LazyLock<Regex> = LazyLock::new(|| {
    let blob = today("_BASE64_BLOB_RE").zip(today("_UUID_RE"));
    let both = blob.and_then(|(blob, uuid)| Regex::new(&format!("{blob}|{uuid}")).ok());
    both.unwrap_or_else(|| end("what isn't scanned"))
});

/// The expression that today's scan compiles under this name.
fn today(name: &str) -> Option<&'static str> {
    let (_, from) = TODAY.split_once(&format!("\n{name} = re.compile("))?;
    let (expression, rest) = from.trim_start().strip_prefix("r\"")?.split_once('"')?;
    (!expression.is_empty() && rest.trim_start().starts_with(')')).then_some(expression)
}

/// What is scanned of a request.
#[derive(Default)]
struct Texts {
    /// All of it as it came, except that the escapes in its texts are undone.
    request: String,
    /// Each text in a line of its own, behind the name of its field, which can tell that it is a secret. A text in a list has
    /// the name of the list. `krepis.session_dlp` scans the same.
    fields: String,
    /// What a model reads, line after line, because the lines of one text can be a list.
    lines: String,
}

impl Texts {
    fn of(body: &str, deadline: Instant) -> Result<Self> {
        let (mut texts, mut rest) = (Self::default(), body);
        let (mut name, mut around): (Rc<str>, Vec<Rc<str>>) = ("".into(), Vec::new());
        while let Some((between, after)) = rest.split_once('"') {
            if Instant::now() >= deadline {
                return Err(too_slow());
            }
            let whole;
            (whole, rest) = unescaped(after).told("the body")?;
            let text = NO_SECRET.replace_all(&whole, "[left out]");
            texts.request.extend([between, "\"", &text, "\""]);
            for sign in between.chars() {
                match sign {
                    '{' | '[' => around.push(Rc::clone(&name)),
                    '}' | ']' => name = around.pop().told("the body")?,
                    _ => {}
                }
            }
            if rest.trim_start().starts_with(':') {
                name = (*text).into();
                continue;
            }
            if texts.fields.len() + name.len() + whole.len() > LONGEST {
                return Err(Fault::new("a request that is too long to scan"));
            }
            texts.fields.extend(["\"", &name, "\" = ", &text, "\n"]);
            let read = !between.trim_end().ends_with(':') || READ.contains(&&*name);
            // Many empty lines would tear a secret apart.
            if read && !text.trim().is_empty() {
                texts.lines.extend([&text, "\n"]);
            }
        }
        texts.request += rest;
        Ok(texts)
    }
}

/// A text of JSON up to its end, and what comes after it. Half an emoji, which a program leaves that cuts a text, becomes the
/// sign for "unreadable", because Rust's texts can't hold it.
fn unescaped(mut rest: &str) -> Option<(String, &str)> {
    let unit = |digits: &str| u16::from_str_radix(digits.get(..4)?, 16).ok();
    let mut text = String::new();
    loop {
        let at = rest.find(['"', '\\'])?;
        text += &rest[..at];
        if rest[at..].starts_with('"') {
            return Some((text, &rest[at + 1..]));
        }
        let mut signs = rest[at + 1..].chars();
        let sign = signs.next()?;
        rest = signs.as_str();
        text.push(match sign {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'b' => '\u{8}',
            'f' => '\u{c}',
            'u' => {
                let first = unit(rest)?;
                rest = &rest[4..];
                let second = rest.strip_prefix("\\u").and_then(unit);
                let both = second.and_then(|second| String::from_utf16(&[first, second]).ok());
                match both.filter(|both| both.chars().count() == 1) {
                    Some(emoji) => {
                        rest = &rest[6..];
                        emoji.chars().next()?
                    }
                    None => char::from_u32(first.into()).unwrap_or(char::REPLACEMENT_CHARACTER),
                }
            }
            itself => itself,
        });
    }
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
    use std::sync::LazyLock;

    // Compiled once. In parts, so that the repository's own secret scan sees no key here.
    pub static SCAN: LazyLock<Arc<Scan>> = LazyLock::new(|| {
        Arc::new(Scan::new(
            RulesDatabase::from_rule_collection(crate::rules::all().unwrap()).unwrap(),
        ))
    });

    pub fn key() -> String {
        format!("sk-ant-{}-{}", "api03", "planted".repeat(3))
    }

    fn found(body: &str) -> bool {
        !SCAN.rules(body.as_bytes()).unwrap().is_empty()
    }

    fn random(seed: usize) -> String {
        let signs = "q7Zp2Lx9Vb4Nc8Rt1Ky6Wm3Hd5".chars().cycle();
        signs.skip(seed).step_by(5).take(64).collect()
    }

    #[test]
    fn a_secret_is_found_wherever_a_request_can_hold_it() {
        let key = key();
        let line = |part: &str| format!("-----{part} RSA PRIVATE KEY-----");
        let guess = "q7Zp2Lx9Vb4Nc8Rt1Ky6Wm3Hd5";
        // Its lines are a list whose first text repeats.
        let pem = [line("BEGIN"), random(1), random(2), line("END")];
        // The lines of one text, which a rule wants to see without anything between them.
        let lines = [
            r#""Name": "/a/b","#,
            r#""Type": "SecureString","#,
            concat!(r#""Val"#, r#"ue": "invented-1""#),
        ];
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
        for body in [
            json!({"messages": [{"content": format!("line one\nkey {key}")}]}).to_string(),
            json!({"input": [{"arguments": json!({"id": key}).to_string()}]}).to_string(),
            json!({"input": {key.clone(): [1, null, true, 0.5]}}).to_string(),
            json!({"api_key": random(0)}).to_string(),
            json!({"password": [concat!("q7Zp2Lx9Vb4N", "$winter42")]}).to_string(),
            json!({"input": [line("BEGIN"), pem]}).to_string(),
            json!({"input": curl}).to_string(),
            json!({"input": lines}).to_string(),
            // The name of the list tells that its last text is a key, also after an object with names of its own.
            json!({"api_keys": [{"note": "a"}, "old", guess]}).to_string(),
            json!({"input": {"command": concat!("curl https", "://example.org -u alice", ":q7Zpa9")}}).to_string(),
            json!({"input": {"Name": "/a/b", "Type": "SecureString", concat!("Val", "ue"): "invented-1"}}).to_string(),
            json!({"content": [{"type": "text", "text": "IbPassword"}, {"type": "text", "text": concat!("= ", "invented-1")}]})
                .to_string(),
            // The provider can take the first of two fields, or the second.
            format!(r#"{{"input": "{key}", "input": "x"}}"#),
            format!(r#"{{"input": "\ud83d {key}"}}"#),
        ] {
            assert!(found(&body), "{body}");
        }
    }

    #[test]
    fn a_model_name_an_id_or_half_an_emoji_refuses_no_request() {
        for body in [
            r#"{"input":"half of one \ud83d, \\ud83d, \ud83d\ude00", "n": [1, -1, 0.5, null, true, 18446744073709551617]}"#,
            r#"{"input":"api key claude-credit-sonnet-4-6 (stream_broken), key claude-sonnet-5, api_key=gemini-3.5-flash"}"#,
            concat!(
                r#"{"input": "hi", "prompt_cache_"#,
                r#"key": "01a2c2d2-7e8f"#,
                "-7502-93c7-b8e8697981c8\"}"
            ),
        ] {
            assert!(!found(body), "{body}");
        }
    }

    #[test]
    fn what_cannot_be_scanned_whole_is_refused() {
        let long = json!({"n ".repeat(1 << 19): vec!["a"; 64]}).to_string();
        // Although an image is left out.
        let image = json!({"data": "A".repeat(LARGEST_REQUEST)}).to_string();
        for body in [r#"{"input": "a\uZZZZb"}"#, r#"{"input": "a"} "b""#, &long, &image] {
            assert!(SCAN.rules(body.as_bytes()).is_err());
        }
        let now = Instant::now();
        assert!(Texts::of(r#"{"input": "a"}"#, now).is_err());
        assert!(SCAN.found("text", &ScanControl::default().with_deadline(now)).is_err());
    }

    #[test]
    fn only_a_whole_id_or_a_long_run_is_left_out() {
        let (id, run) = ("0f8fad5b-d9cb-469f-a165-70867728950e", "A".repeat(2000));
        for left_out in [id, &run] {
            assert_eq!(NO_SECRET.replace_all(left_out, ""), "");
        }
        for scanned in [&format!("{id}0"), &format!("0{id}"), &run[1..], "words"] {
            assert!(!NO_SECRET.is_match(scanned), "{scanned}");
        }
    }
}
