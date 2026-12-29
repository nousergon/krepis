//! Takes the secrets out of a request.
//!
//! Each round looks at every string and every field's name, and then takes what it found out of the whole request, because
//! a secret that one place gives away can stand in another without a sign. A request is sent only after a round that found
//! nothing.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{Scanner, ScannerConfig};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const WHOLE: &str = "[proxy-redacted: secret-content]";
/// After this many rounds that found something, a text with a secret goes as a whole.
const ROUNDS: usize = 3;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";
/// The one rule that looks at several fields together: AWS's answer for a secret parameter. No single string shows it.
const PARAMETER: &str = "nousergon-ssm-secure-string-response";

pub struct Scan(Scanner);

pub struct Clean {
    pub body: Vec<u8>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// What one round found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// Texts that set off a rule with something that isn't in them as such. No part of them can stay.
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
            let mut found = Found::default();
            let mut keys = BTreeSet::new();
            self.look("", &request, &mut keys, &mut found)?;
            self.look_at_keys(&keys, &mut found)?;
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

    fn look<'a>(&self, field: &str, value: &'a Value, keys: &mut BTreeSet<&'a str>, found: &mut Found) -> Result<()> {
        match value {
            Value::String(text) => self.look_at(Some(field), text, found)?,
            Value::Array(items) => {
                for item in items {
                    self.look(field, item, keys, found)?;
                }
            }
            Value::Object(fields) => {
                if let Some(secret) = secret_parameter(fields) {
                    found.secrets.insert(secret.into(), PARAMETER.into());
                }
                for (key, value) in fields {
                    keys.insert(key);
                    self.look(key, value, keys, found)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// All at once, and one by one only if that finds something: most requests repeat the same few names.
    fn look_at_keys(&self, keys: &BTreeSet<&str>, found: &mut Found) -> Result<()> {
        let all = keys.iter().copied().collect::<Vec<_>>().join("\n");
        let mut any = Found::default();
        self.look_at(None, &all, &mut any)?;
        if !any.secrets.is_empty() || !any.texts.is_empty() {
            for key in keys {
                self.look_at(None, key, found)?;
            }
        }
        Ok(())
    }

    /// Some rules need the name of the field as well, as in an assignment.
    fn look_at(&self, field: Option<&str>, text: &str, found: &mut Found) -> Result<()> {
        let findings = match field {
            Some(field) => self.0.scan_bytes(format!("{} = {text}", Value::from(field)).as_bytes()),
            None => self.0.scan_bytes(text.as_bytes()),
        };
        for finding in findings.map_err(|_| Fault::new("the scan failed"))? {
            let (secret, rule) = (finding.secret.clone(), finding.rule_id.clone());
            if !finding.rule().visible() || rule == GUESS && is_model_name(&secret) {
                continue;
            }
            if !secret.is_empty() && (text.contains(&secret) || field.is_some_and(|field| field.contains(&secret))) {
                if let Some(value) = assigned(&secret) {
                    found.secrets.insert(value.into(), rule.clone());
                }
                found.secrets.insert(secret, rule);
            } else {
                found.texts.insert(text.into(), rule);
            }
        }
        Ok(())
    }
}

impl Found {
    fn take_out(&self, value: &mut Value, path: &mut Vec<String>, whole: bool) -> Result<()> {
        match value {
            Value::String(text) => {
                if let Some(clean) = self.without(text, whole) {
                    if must_stay(path) {
                        return Err(Fault::new("a secret in a field that can't be changed"));
                    }
                    *text = clean;
                }
            }
            Value::Array(items) => {
                for item in items {
                    path.push(String::new());
                    self.take_out(item, path, whole)?;
                    path.pop();
                }
            }
            Value::Object(fields) => {
                for (key, mut field) in std::mem::take(fields) {
                    let clean = self.without(&key, whole);
                    path.push(key.clone());
                    self.take_out(&mut field, path, whole)?;
                    path.pop();
                    // Fields that would get the same name each keep one of their own.
                    let mut name = clean.unwrap_or(key);
                    while fields.contains_key(&name) {
                        name.push('+');
                    }
                    fields.insert(name, field);
                }
            }
            _ => {}
        }
        Ok(())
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

/// Some rules take an assignment for the secret, with the name. Elsewhere the value can stand alone.
fn assigned(secret: &str) -> Option<&str> {
    let (_, value) = secret.rsplit_once(['=', ':'])?;
    let value = value.trim_matches(|c: char| c.is_whitespace() || c == '"' || c == '\'');
    (value.len() >= 8).then_some(value)
}

/// The value of a secret parameter, by the same shape as the rule has: from eight characters on.
fn secret_parameter(fields: &Map<String, Value>) -> Option<&str> {
    let value = fields.get("Value")?.as_str()?;
    let secret = fields.get("Type")? == "SecureString" && value.len() >= 8 && !value.starts_with("[proxy-redacted:");
    secret.then_some(value)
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
        let request =
            json!({"input": [{"content": "IbPassword = madeup-pass-9"}, {"content": "try madeup-pass-9 there"}]});
        let (out, _) = sent(&request).unwrap();
        assert!(!out.to_string().contains("madeup"), "{out}");
        assert!(out["input"][1]["content"].as_str().unwrap().ends_with(" there"));
    }

    #[test]
    fn a_secret_parameter_goes_when_only_the_fields_beside_it_tell() {
        let answer =
            json!({"Parameter": {"Name": "/a/b", "Type": "SecureString", "Value": "plain words", "Version": 1}});
        let (out, rules) = sent(&json!({"input": [{"arguments": answer}]})).unwrap();
        assert!(rules.contains(PARAMETER) && !out.to_string().contains("plain words"));
        assert_eq!(out["input"][0]["arguments"]["Parameter"]["Name"], "/a/b");
    }

    #[test]
    fn a_text_whose_replacement_sets_off_a_rule_again_is_sent_without_it() {
        let (out, _) =
            sent(&json!({"input": concat!("get http://cafeb4b3:d3adb3", "3f@gems.contribsys.com/ now")})).unwrap();
        assert_eq!(out, json!({"input": WHOLE}));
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
    }
}
