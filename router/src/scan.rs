//! Finds the secrets in a request. It is scanned as it came, and never taken apart or changed: it goes on, or it is refused.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{ScanAborted, ScanControl, Scanner, ScannerConfig};
use serde::de::IgnoredAny;
use std::{
    collections::BTreeSet,
    sync::Arc,
    time::{Duration, Instant},
};

/// For the scans of one request. Hundreds of thousands of passwords in one take longer.
const LONGEST_TIME: Duration = Duration::from_secs(120);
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

    /// The rules that find a secret in the request. An error says why it can't be scanned, and never holds a secret.
    pub fn rules(&self, body: &[u8]) -> Result<BTreeSet<String>> {
        let body = std::str::from_utf8(body).told("the body")?;
        let _: IgnoredAny = serde_json::from_str(body).told("the body")?;
        let texts = Texts::of(body).told("the body")?;
        let limit = ScanControl::default().with_deadline(Instant::now() + LONGEST_TIME);
        let mut rules = self.found(&texts.request, &limit)?;
        rules.extend(self.found(&texts.read, &limit)?);
        Ok(rules)
    }

    /// Ends the program if the scanner fails, because then no request can be scanned.
    fn found(&self, text: &str, limit: &ScanControl) -> Result<BTreeSet<String>> {
        let findings = match self.0.scan_bytes_with_control(text.as_bytes(), limit) {
            Err(error) if error.is::<ScanAborted>() => {
                return Err(Fault::new("a request that takes too long to scan"));
            }
            findings => findings.unwrap_or_else(|_| crate::serve::end("the scanner")),
        };
        let visible = findings.into_iter().filter(|finding| finding.rule().visible());
        let real = visible.filter(|finding| !(finding.rule_id == GUESS && is_model_name(&finding.secret)));
        Ok(real.map(|finding| finding.rule_id).collect())
    }
}

/// What is scanned of a request. Together the two are at most twice as long as it is.
#[derive(Default)]
struct Texts {
    /// All of it as it came, except that the escapes in its texts are undone, and that no bracket stands between a field's
    /// name and the first text of its list.
    request: String,
    /// What a model reads, line after line without anything between, because a secret can go on from one text into the next.
    read: String,
}

impl Texts {
    /// None only for a body that isn't JSON.
    fn of(body: &str) -> Option<Self> {
        let (mut texts, mut rest, mut name) = (Self::default(), body, String::new());
        while let Some((between, after)) = rest.split_once('"') {
            let text;
            (text, rest) = unescaped(after)?;
            texts.request.extend([&between.replace('[', ""), "\"", &text, "\""]);
            if rest.trim_start().starts_with(':') {
                name = text;
            } else if text.trim().is_empty() {
                // Many empty lines would tear a secret apart.
            } else if !between.trim_end().ends_with(':') || READ.contains(&name.as_str()) {
                texts.read.extend([&text, "\n"]); // in a list, or in one of these fields
            }
        }
        texts.request += rest;
        Some(texts)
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
    pub static SCAN: LazyLock<Scan> =
        LazyLock::new(|| Scan::new(RulesDatabase::from_rule_collection(crate::rules::all().unwrap()).unwrap()));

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
            json!({"input": {"Name": "/a/b", "Type": "SecureString", "Value": "invented-1"}}).to_string(),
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
    fn a_model_name_or_half_an_emoji_refuses_no_request() {
        for body in [
            r#"{"input":"half of one \ud83d, \\ud83d, \ud83d\ude00", "n": [1, -1, 0.5, null, true, 18446744073709551617]}"#,
            r#"{"input":"api key claude-credit-sonnet-4-6 (stream_broken), key claude-sonnet-5, api_key=gemini-3.5-flash"}"#,
        ] {
            assert!(!found(body), "{body}");
        }
    }

    #[test]
    fn what_cannot_be_scanned_whole_is_refused() {
        for body in [r#"{"input": "a\uZZZZb"}"#, r#"{"input": "a"} "b""#] {
            assert!(SCAN.rules(body.as_bytes()).is_err());
        }
        let over = ScanControl::default().with_deadline(Instant::now());
        assert!(SCAN.found("text", &over).is_err());
    }
}
