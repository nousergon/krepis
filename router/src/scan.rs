//! Finds the secrets in a request: every value that is a text is scanned with the name of its field. The request itself is
//! never changed. It goes on as it came, or it is refused.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{ScanAborted, ScanControl, Scanner, ScannerConfig};
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use std::{
    collections::{BTreeSet, HashSet},
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

/// For each text that is scanned. The one with the names of the fields can be longer than the request.
const LONGEST: usize = 64 << 20;
/// For the scans of one request. Hundreds of thousands of passwords in one take longer.
const LONGEST_TIME: Duration = Duration::from_secs(120);
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";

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
        let texts = match Texts::of(body) {
            Err(_) => Texts::of(&without_half_signs(body)).told("the body")?,
            Ok(texts) => texts,
        };
        let limit = ScanControl::default().with_deadline(Instant::now() + LONGEST_TIME);
        let mut rules = self.found(&texts.named.text, &limit)?;
        rules.extend(self.found(&texts.once.text, &limit)?);
        if texts.all != texts.once.text {
            rules.extend(self.found(&texts.all, &limit)?);
        }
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

/// What a request says, as texts to scan.
#[derive(Default)]
struct Texts {
    /// Each value behind the name of its field, which can tell that it is a secret, and the names.
    named: Lines,
    /// The same without the names before the texts of a list, because these can be the lines of one text, and a secret can go
    /// on from one line into the next. Each is there once, because one that repeats, such as an empty line, can tear a
    /// secret apart.
    once: Lines,
    /// Like `once`, but with every repeat, because a line can belong to more than one secret, such as the one that a key
    /// begins with.
    all: String,
}

/// Different lines, in the order in which they came.
#[derive(Default)]
struct Lines {
    text: String,
    seen: HashSet<String>,
}

impl Lines {
    fn add<E: Error>(&mut self, line: String) -> std::result::Result<(), E> {
        if !self.seen.contains(&line) {
            append(&mut self.text, &line)?;
            self.seen.insert(line);
        }
        Ok(())
    }
}

fn append<E: Error>(text: &mut String, line: &str) -> std::result::Result<(), E> {
    if text.len() + line.len() > LONGEST {
        return Err(E::custom("too long"));
    }
    *text += line;
    Ok(())
}

impl Texts {
    fn of(body: &str) -> serde_json::Result<Self> {
        let mut texts = Self::default();
        let mut json = serde_json::Deserializer::from_str(body);
        Add {
            name: "",
            in_list: false,
            to: &mut texts,
        }
        .deserialize(&mut json)?;
        json.end()?;
        Ok(texts)
    }
}

/// Reads a value. An element of a list has the name of the list.
struct Add<'a> {
    name: &'a str,
    in_list: bool,
    to: &'a mut Texts,
}

impl<'de> DeserializeSeed<'de> for Add<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> std::result::Result<(), D::Error> {
        json.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Add<'_> {
    type Value = ();

    fn expecting(&self, to: &mut fmt::Formatter) -> fmt::Result {
        to.write_str("JSON")
    }

    fn visit_str<E: Error>(self, text: &str) -> std::result::Result<(), E> {
        let named = format!("\"{}\" = {text}\n", self.name);
        let line = if self.in_list {
            format!("{text}\n")
        } else {
            named.clone()
        };
        self.to.named.add(named)?;
        append(&mut self.to.all, &line)?;
        self.to.once.add(line)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> std::result::Result<(), A::Error> {
        while items
            .next_element_seed(Add {
                name: self.name,
                in_list: true,
                to: self.to,
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> std::result::Result<(), A::Error> {
        while let Some(name) = fields.next_key::<String>()? {
            fields.next_value_seed(Add {
                name: &name,
                in_list: false,
                to: self.to,
            })?;
            self.to.named.add(name + "\n")?;
        }
        Ok(())
    }

    // No rule finds a secret in these.
    fn visit_unit<E>(self) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<(), E> {
        Ok(())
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
        // Its lines are a list whose first text repeats, and one between its parts repeats more often than the rule allows.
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
            json!({"input": ["IbPassword", concat!("= ", "invented-1")]}).to_string(),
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
        for body in [
            r#"{"input": "a\uZZZZb"}"#.into(),
            r#"{"input": "a"} "b""#.into(),
            json!({"n".repeat(1000): (0..70_000).map(|i| i.to_string()).collect::<Vec<_>>()}).to_string(),
            json!({"n".repeat(1 << 20): (0..63).map(|i| i.to_string()).collect::<Vec<_>>()}).to_string(),
        ] {
            assert!(SCAN.rules(body.as_bytes()).is_err());
        }
        let over = ScanControl::default().with_deadline(Instant::now());
        assert!(SCAN.found("text", &over).is_err());
    }
}
