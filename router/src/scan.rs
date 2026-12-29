//! Takes the secrets out of a request.
//!
//! A request is read as names and values, also where JSON stands inside a text. Each round looks at all of them, and then
//! takes what it found out of the whole request, because a secret that one place gives away can stand in another without a
//! sign. A request is sent only after a round that found nothing.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{Scanner, ScannerConfig};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const WHOLE: &str = "[proxy-redacted: secret-content]";
/// After this many rounds that found something, a text with a secret goes as a whole.
const ROUNDS: usize = 3;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";
/// A shorter value goes only where its name tells. Elsewhere the same characters mean something else.
const SHORTEST: usize = 6;

pub struct Scan(Scanner);

pub struct Clean {
    pub body: Vec<u8>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// What a round looks at. Most requests repeat the same names and values, and each is looked at once.
#[derive(Default)]
struct Places {
    /// A name and its value, where the value is a text or a number.
    values: BTreeSet<(String, String)>,
    names: BTreeSet<String>,
    /// AWS's answers for a parameter: a text in the order of AWS, and the value in it. Our rule needs the fields together.
    parameters: BTreeSet<(String, String)>,
}

impl Places {
    fn read(&mut self, name: &str, value: &Value) {
        match value {
            Value::String(text) => {
                self.values.insert((name.into(), text.clone()));
                for (_, inside) in parts(text) {
                    if let Some(inside) = inside {
                        self.read("", &inside);
                    }
                }
            }
            Value::Number(number) => {
                self.values.insert((name.into(), number.to_string()));
            }
            Value::Array(items) => items.iter().for_each(|item| self.read(name, item)),
            Value::Object(fields) => {
                self.parameters.extend(parameter(fields));
                for (name, value) in fields {
                    self.names.insert(name.clone());
                    self.read(name, value);
                }
            }
            Value::Null | Value::Bool(_) => {}
        }
    }
}

/// What one round found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// Texts that set off a rule together with their name. No part of them can stay.
    texts: BTreeMap<String, String>,
}

impl Scan {
    pub fn new(rules: RulesDatabase) -> Self {
        Self(Scanner::with_config(
            Arc::new(rules),
            ScannerConfig {
                enable_dedup: false,
                ..Default::default()
            },
        ))
    }

    /// The request without its secrets. An error says why it must not be sent, and never holds a secret.
    pub fn clean(&self, body: &[u8]) -> Result<Clean> {
        let mut request: Value = serde_json::from_slice(body).told("the body")?;
        let mut rules = BTreeSet::new();
        for round in 0..=ROUNDS {
            let mut places = Places::default();
            places.read("", &request);
            let found = self.look(&places)?;
            if found.secrets.is_empty() && found.texts.is_empty() {
                // Always what was scanned: a repeated key, for example, is dropped by the parser and was never seen.
                let body = serde_json::to_vec(&request).told("the clean request")?;
                return Ok(Clean { body, rules });
            }
            rules.extend(found.secrets.values().chain(found.texts.values()).cloned());
            // What replaced a secret can set off a rule itself. Refusing would block the conversation for good.
            found.take_out(&mut request, &mut Vec::new(), round + 1 >= ROUNDS)?;
        }
        Err(Fault::new("a text that never scans clean"))
    }

    fn look(&self, places: &Places) -> Result<Found> {
        let mut found = Found::default();
        for (name, value) in &places.values {
            if is_ours(value) {
                continue; // its name would set off the same rule again
            }
            for (secret, rule) in self.secrets(&format!("{name} = {value}"))? {
                let alone: Vec<_> = assigned(&secret)
                    .filter(|part| value.contains(part))
                    .map(str::to_owned)
                    .collect();
                found.secrets.extend(alone.into_iter().map(|part| (part, rule.clone())));
                if value.contains(&secret) || name.contains(&secret) {
                    found.secrets.insert(secret, rule);
                } else {
                    found.texts.insert(value.clone(), rule);
                }
            }
        }
        for name in &places.names {
            found.secrets.extend(self.secrets(name)?);
        }
        for (text, value) in &places.parameters {
            found
                .secrets
                .extend(self.secrets(text)?.into_iter().map(|(_, rule)| (value.clone(), rule)));
        }
        Ok(found)
    }

    /// Each with its rule.
    fn secrets(&self, text: &str) -> Result<Vec<(String, String)>> {
        let findings = self
            .0
            .scan_bytes(text.as_bytes())
            .map_err(|_| Fault::new("the scan failed"))?;
        let visible = findings.into_iter().filter(|finding| finding.rule().visible());
        Ok(visible
            .map(|finding| (finding.secret.clone(), finding.rule_id.clone()))
            .filter(|(secret, rule)| !is_ours(secret) && !(rule == GUESS && is_model_name(secret)))
            .collect())
    }
}

impl Found {
    /// Whether it changed anything.
    fn take_out(&self, value: &mut Value, path: &mut Vec<String>, whole: bool) -> Result<bool> {
        let mut changed = false;
        match value {
            Value::String(text) => {
                let mut clean = String::new();
                for (part, mut inside) in parts(text) {
                    // Parsed, because a secret is written there with escapes.
                    path.push("{}".into());
                    let mut part = part.to_owned();
                    if let Some(json) = &mut inside
                        && self.take_out(json, path, whole)?
                    {
                        part = json.to_string();
                    }
                    clean += &part;
                    path.pop();
                }
                let clean = self.without(&clean, whole).unwrap_or(clean);
                changed = clean != *text;
                if changed && must_stay(path) {
                    return Err(Fault::new("a secret in a field that can't be changed"));
                }
                *text = clean;
            }
            Value::Number(number) => {
                if let Some(clean) = self.without(&number.to_string(), whole) {
                    *value = Value::String(clean);
                    changed = true;
                }
            }
            Value::Array(items) => {
                for item in items {
                    path.push(String::new());
                    changed |= self.take_out(item, path, whole)?;
                    path.pop();
                }
            }
            Value::Object(fields) => {
                for (key, mut field) in std::mem::take(fields) {
                    let clean = self.without(&key, whole);
                    changed |= clean.is_some();
                    path.push(key.clone());
                    changed |= self.take_out(&mut field, path, whole)?;
                    path.pop();
                    // Fields that would get the same name each keep one of their own.
                    let mut name = clean.unwrap_or(key);
                    while fields.contains_key(&name) {
                        name.push('+');
                    }
                    fields.insert(name, field);
                }
            }
            Value::Null | Value::Bool(_) => {}
        }
        Ok(changed)
    }

    /// The text without the secrets, or none if it has none. Places that overlap are one.
    fn without(&self, text: &str, whole: bool) -> Option<String> {
        if self.texts.contains_key(text) {
            return Some(WHOLE.into());
        }
        let mut places: Vec<_> = self
            .secrets
            .iter()
            .flat_map(|(secret, rule)| {
                text.match_indices(secret.as_str())
                    .map(move |(at, _)| (at, at + secret.len(), rule))
            })
            .collect();
        if places.is_empty() {
            return None;
        }
        if whole {
            return Some(WHOLE.into());
        }
        places.sort_unstable();
        places.dedup_by(|next, kept| {
            let joins = next.0 < kept.1;
            if joins {
                kept.1 = kept.1.max(next.1);
            }
            joins
        });
        let (mut out, mut last) = (String::new(), 0);
        for (start, end, rule) in places {
            out += &format!("{}[proxy-redacted:{rule}:{}chars]", &text[last..start], end - start);
            last = end;
        }
        Some(out + &text[last..])
    }
}

/// A text in its parts: JSON objects, parsed, and what stands around them.
fn parts(text: &str) -> Vec<(&str, Option<Value>)> {
    let (mut out, mut rest, mut from) = (Vec::new(), text, 0);
    while let Some(at) = rest[from..].find('{').map(|at| from + at) {
        let mut read = serde_json::Deserializer::from_str(&rest[at..]).into_iter::<Value>();
        let Some(Ok(value)) = read.next() else {
            from = at + 1;
            continue;
        };
        let end = at + read.byte_offset();
        out.push((&rest[..at], None));
        out.push((&rest[at..end], Some(value)));
        (rest, from) = (&rest[end..], 0);
    }
    out.push((rest, None));
    out
}

/// AWS's answer for a parameter, as AWS writes it, whatever the order of the fields was. A quote would end the value for
/// the rule, so another sign takes its place.
fn parameter(fields: &Map<String, Value>) -> Option<(String, String)> {
    let value = fields.get("Value")?.as_str().filter(|value| !is_ours(value))?;
    let plain = value.replace(['"', '\\'], "_");
    let text = format!(
        r#""Name": {}, "Type": {}, "Value": {}"#,
        fields.get("Name")?,
        fields.get("Type")?,
        json!(plain)
    );
    Some((text, value.into()))
}

/// Some rules take an assignment for the secret, with the name. Elsewhere the value can stand alone: all of it, or up to
/// where a list or a line of settings goes on.
fn assigned(secret: &str) -> impl Iterator<Item = &str> {
    let around = |c: char| c.is_whitespace() || "\"',;".contains(c);
    let value = secret
        .split_once(['=', ':'])
        .map(|(_, value)| value.trim_matches(around));
    let first = value.and_then(|value| value.split(['"', '\'', ',', ';']).next());
    value
        .into_iter()
        .chain(first)
        .filter(|part| part.chars().count() >= SHORTEST && !is_ours(part))
}

/// Whether the whole text is what we put in a secret's place.
fn is_ours(text: &str) -> bool {
    let inside = text
        .strip_prefix("[proxy-redacted:")
        .and_then(|rest| rest.strip_suffix("chars]"));
    let rule_and_length = inside.and_then(|inside| inside.rsplit_once(':'));
    text == WHOLE
        || rule_and_length.is_some_and(|(rule, length)| {
            rule.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && length.bytes().all(|b| b.is_ascii_digit())
        })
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

/// Whether the provider refuses the request once this field changed: an identifier that another message refers
/// to, or reasoning that the provider signed or encrypted. A tool's arguments with the same names sit deeper.
/// An element of a list has no name.
fn must_stay(path: &[String]) -> bool {
    matches!(
        path.iter().map(String::as_str).collect::<Vec<_>>()[..],
        ["previous_response_id" | "conversation"]
            | ["conversation", "id"]
            | [
                "input",
                "",
                "id" | "call_id" | "item_id" | "approval_request_id" | "encrypted_content"
            ]
            | ["messages", "", "tool_call_id"]
            | ["messages" | "input", "", "tool_calls", "", "id"]
            | [
                "messages" | "input",
                "",
                "content" | "thinking_blocks",
                "",
                "id" | "tool_use_id" | "signature" | "data"
            ]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::LazyLock;

    // Compiled once. In parts, so that the repository's own secret scan sees no key here.
    static SCAN: LazyLock<Scan> =
        LazyLock::new(|| Scan::new(RulesDatabase::from_rule_collection(crate::rules::all().unwrap()).unwrap()));

    fn key() -> String {
        format!("sk-ant-{}-{}", "api03", "planted".repeat(3))
    }

    fn sent(request: &Value) -> Result<(Value, BTreeSet<String>)> {
        let clean = SCAN.clean(&serde_json::to_vec(request).unwrap())?;
        Ok((serde_json::from_slice(&clean.body).unwrap(), clean.rules))
    }

    #[test]
    fn a_secret_stays_nowhere_in_a_request_and_the_text_around_it_does() {
        let key = key();
        let request = json!({"system": format!("use {key} now"), "max_tokens": 5, "messages": [
            {"role": "user", "content": format!("line one\nkey {key} and {key}\nline three")},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"arguments": json!({"id": key}).to_string()}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "nothing here"}]});
        let (out, rules) = sent(&request).unwrap();
        assert!(!rules.is_empty() && !out.to_string().contains("planted"));
        assert!(
            out["messages"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with("line one\nkey [proxy-redacted:")
        );
        assert_eq!(out["messages"][2], request["messages"][2]);
    }

    #[test]
    fn a_request_without_a_secret_is_sent_as_it_came() {
        let body = r#"{"model":"m","temperature":0.10,"seed":12345678901234567890123,"messages":[{"role":"user","content":"a \"b\" é"}]}"#;
        assert_eq!(
            String::from_utf8(SCAN.clean(body.as_bytes()).unwrap().body).unwrap(),
            body
        );
    }

    #[test]
    fn the_value_goes_and_not_only_what_names_it() {
        for (before, secret) in [
            ("IbPassword = ", "madeup-pass-9".to_owned()),
            (concat!("IQoJb3JpZ2lu", "X2Vj"), "Zq7Lx9Vb4N".repeat(12)),
            // Its rule names the group that is the secret; the first one is only the word "token".
            ("sonar_token = ", "q7zp2lx9vb4nc8rt".repeat(3)[..40].to_owned()),
        ] {
            let (out, _) = sent(&json!({"input": format!("x {before}{secret} y")})).unwrap();
            assert!(!out.to_string().contains(&secret), "{out}");
        }
        let (out, _) =
            sent(&json!({"input": [{"arguments": {"api_key": concat!("q7Zp2Lx9Vb4N", "c8Rt1Ky6Wm3Hd5"), "path": "src/main.py"}}]}))
                .unwrap();
        assert!(!out.to_string().contains("q7Zp2") && out["input"][0]["arguments"]["path"] == "src/main.py");
    }

    #[test]
    fn a_secret_that_is_a_fields_name_goes_and_its_value_stays() {
        let key = key();
        let mut arguments = json!({"first": 1, "last": null});
        arguments[&key] = json!("a value");
        arguments[format!("{key} ")] = json!([]);
        let (out, rules) = sent(&json!({"input": [{"arguments": arguments}]})).unwrap();
        let fields = out["input"][0]["arguments"].as_object().unwrap();
        assert!(!rules.is_empty() && !out.to_string().contains("planted"), "{out}");
        let values: Vec<_> = fields.values().collect();
        assert_eq!(values, [&json!(1), &json!(null), &json!("a value"), &json!([])]);
    }

    #[test]
    fn a_secret_that_one_message_gives_away_goes_from_every_other_too() {
        for (tells, secret) in [
            (json!("IbPassword = madeup-pass-9"), "madeup-pass-9"),
            (json!("fixloginid=\"trader7\", next"), "trader7"),
            (json!("FIXLoginId=trader7;FIXPassword=x"), "trader7"),
            (json!("FIXPassword = winter:42"), "winter:42"),
            (json!("FIXPassword = winter42=="), "winter42=="),
            (json!({"FIXLoginId": "trader7"}), "trader7"),
            (json!(r#"{"a":[{"FIXLoginId":"trader7","n":1}]}"#), "trader7"),
            (
                json!(r#"got {"Value": "winter: 42=", "Type": "SecureString", "Name": "/a"} back"#),
                "winter: 42=",
            ),
            (
                json!(r#"{"Name": "/a", "Type": "SecureString", "Value": "a\"b\\cdefg\u00e9"}"#),
                "a\"b\\cdefgé",
            ),
            (
                json!({"Name": "/a", "Type": "SecureString", "Value": "20280137"}),
                "20280137",
            ),
            (
                json!(format!("Cookie: _gitlab_session={}", "0a1b".repeat(8))),
                "0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b",
            ),
        ] {
            let request = json!({"input": [{"content": tells}, {"content": format!("try {secret} there")}]});
            let secret = json!(secret).to_string();
            let secret = secret.trim_matches('"');
            let (out, _) = sent(&request).unwrap();
            assert!(!out.to_string().contains(secret), "{out}");
            assert!(
                out["input"][1]["content"].as_str().unwrap().ends_with(" there"),
                "{out}"
            );
        }
    }

    #[test]
    fn a_secret_that_is_a_number_goes_too() {
        let parameter = json!({"Name": "/pin", "Type": "SecureString", "Value": "20280137"});
        let (out, _) =
            sent(&json!({"input": [{"arguments": parameter}, {"arguments": {"pin": 20280137, "n": 3}}]})).unwrap();
        assert!(!out.to_string().contains("20280137"), "{out}");
        assert_eq!(out["input"][1]["arguments"]["n"], 3);
    }

    #[test]
    fn a_secret_parameter_goes_when_only_the_fields_beside_it_tell() {
        for value in ["plain words", "[proxy-redacted:a:8chars] plain words"] {
            let answer = json!({"Parameter": {"Name": "/a/b", "Type": "SecureString", "Value": value, "Version": 1}});
            let (out, rules) = sent(&json!({"input": [{"arguments": answer}]})).unwrap();
            assert!(
                rules.contains("custom.nousergon-ssm-secure-string-response")
                    && !out.to_string().contains("plain words")
            );
            assert_eq!(out["input"][0]["arguments"]["Parameter"]["Name"], "/a/b");
        }
        let other = json!({"Name": "a label", "Type": "SecureString", "Value": "plain words"});
        let request = json!({"input": [{"arguments": other}]});
        assert_eq!(sent(&request).unwrap(), (request, BTreeSet::new()));
    }

    #[test]
    fn a_text_whose_replacement_sets_off_a_rule_again_is_sent_without_it() {
        let (out, _) =
            sent(&json!({"input": concat!("get http://cafeb4b3:d3adb3", "3f@gems.contribsys.com/ now")})).unwrap();
        let text = out["input"].as_str().unwrap();
        assert!(text.starts_with("get http://[proxy-redacted:") && text.ends_with("@gems.contribsys.com/ now"));
        assert!(!text.contains("cafeb4b3") && !text.contains("d3adb33f"));
    }

    #[test]
    fn a_model_name_is_not_taken_for_a_key() {
        let request = json!({"input": "failing: api key claude-credit-sonnet-4-6 (stream_broken), key claude-sonnet-5, api_key=gemini-3.5-flash"});
        assert_eq!(sent(&request).unwrap(), (request, BTreeSet::new()));
    }

    #[test]
    fn a_secret_in_a_field_that_the_provider_checks_refuses_the_request() {
        let key = key();
        for request in [
            json!({"previous_response_id": key}),
            json!({"input": [{"type": "reasoning", "encrypted_content": key}]}),
            json!({"messages": [{"role": "tool", "tool_call_id": key}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": key}]}]}),
            json!({"messages": [{"role": "assistant", "thinking_blocks": [{"type": "redacted_thinking", "data": key}]}]}),
        ] {
            let refused = sent(&request).unwrap_err().to_string();
            assert!(!refused.contains("planted"));
        }
    }

    #[test]
    fn no_part_of_a_secret_stays_where_two_findings_overlap_or_one_is_not_in_the_text() {
        let map = |all: &[&str]| all.iter().map(|s| ((*s).to_owned(), "r".to_owned())).collect();
        let found = Found {
            secrets: map(&["cdefgh", "abcdef"]),
            texts: map(&["odd"]),
        };
        let without = |text| found.without(text, false);
        assert_eq!(without("x abcdefgh y").unwrap(), "x [proxy-redacted:r:8chars] y");
        assert_eq!(without("odd").unwrap(), WHOLE);
        assert_eq!(without("x abc y"), None);
        assert_eq!(found.without("x abcdef y", true).unwrap(), WHOLE);
    }
}
