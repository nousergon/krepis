//! Finds the secrets in a request and replaces each one.

use crate::fault::{Fault, Result, Told};
use kingfisher_scanner::{RulesDatabase, Scanner, ScannerConfig};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const WHOLE: &str = "[proxy-redacted: secret-content]";
const ATTEMPTS: usize = 3;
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

#[derive(Clone, Copy)]
enum Step<'a> {
    Key(&'a str),
    Index,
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
        let Ok(mut request) = serde_json::from_slice::<Value>(body) else {
            return Err(Fault::new("the body is not JSON"));
        };
        let mut rules = BTreeSet::new();
        self.rename_keys(&mut request, &mut rules)?;
        self.walk(&mut request, &mut Vec::new(), &mut rules)?;
        // Always what was scanned: a repeated key, for example, is dropped by the parser and was never seen.
        Ok(Clean {
            body: serde_json::to_vec(&request).told("the clean request")?,
            rules,
        })
    }

    /// A secret can be a field's name as well. All names are scanned at once, and one by one only if that finds something.
    fn rename_keys(&self, request: &mut Value, rules: &mut BTreeSet<String>) -> Result<()> {
        let mut keys = BTreeSet::new();
        collect_keys(request, &mut keys);
        let all = keys.iter().map(String::as_str).collect::<Vec<_>>().join("\n");
        if self.found(&all)?.is_empty() {
            return Ok(());
        }
        let mut names = BTreeMap::new();
        for key in keys {
            if let Some(clean) = self.replaced(&[], &key, rules)? {
                names.insert(key, clean);
            }
        }
        if !names.is_empty() {
            rename(request, &names);
        }
        Ok(())
    }

    fn walk<'a>(&self, value: &'a mut Value, path: &mut Vec<Step<'a>>, rules: &mut BTreeSet<String>) -> Result<()> {
        match value {
            Value::String(text) => {
                if let Some(clean) = self.replaced(path, text, rules)? {
                    if must_stay(path) {
                        return Err(Fault::new("a secret in a field that can't be changed"));
                    }
                    *text = clean;
                }
            }
            Value::Array(items) => {
                for item in items {
                    path.push(Step::Index);
                    self.walk(item, path, rules)?;
                    path.pop();
                }
            }
            Value::Object(fields) => {
                let parameter = fields.get("Type").is_some_and(|t| t == "SecureString");
                for (key, field) in fields {
                    if parameter
                        && key == "Value"
                        && let Value::String(secret) = field
                    {
                        *secret = replacement(PARAMETER, secret);
                        rules.insert(PARAMETER.into());
                        continue;
                    }
                    path.push(Step::Key(key));
                    self.walk(field, path, rules)?;
                    path.pop();
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The text without its secrets, or none if it had none. It is scanned again until nothing is found.
    fn replaced(&self, path: &[Step], text: &str, rules: &mut BTreeSet<String>) -> Result<Option<String>> {
        // Some rules need the name of the field as well, as in an assignment.
        let field = path
            .iter()
            .rev()
            .find_map(|s| if let Step::Key(key) = s { Some(*key) } else { None })
            .unwrap_or("");
        let mut now = text.to_owned();
        for attempt in 0..=ATTEMPTS {
            let secrets = self.found(&format!("{} = {now}", Value::from(field)))?;
            if secrets.is_empty() {
                return Ok((attempt > 0).then_some(now));
            }
            rules.extend(secrets.values().cloned());
            // What replaced a secret can set off a rule itself. Refusing would block the conversation for good.
            now = if attempt + 1 == ATTEMPTS {
                WHOLE.into()
            } else {
                without(&now, &secrets)
            };
        }
        Err(Fault::new("a text that never scans clean"))
    }

    /// Each secret in a text, and the rule that found it.
    fn found(&self, text: &str) -> Result<BTreeMap<String, String>> {
        let found = self
            .0
            .scan_bytes(text.as_bytes())
            .map_err(|_| Fault::new("the scan failed"))?;
        Ok(found
            .into_iter()
            .filter(|f| f.rule().visible() && !(f.rule_id == GUESS && is_model_name(&f.secret)))
            .map(|f| (f.secret, f.rule_id))
            .collect())
    }
}

fn collect_keys(value: &Value, keys: &mut BTreeSet<String>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| collect_keys(item, keys)),
        Value::Object(fields) => {
            for (key, field) in fields {
                if !keys.contains(key) {
                    keys.insert(key.clone());
                }
                collect_keys(field, keys);
            }
        }
        _ => {}
    }
}

/// Fields that would get the same name each keep one of their own.
fn rename(value: &mut Value, names: &BTreeMap<String, String>) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(|item| rename(item, names)),
        Value::Object(fields) => {
            for (key, mut field) in std::mem::take(fields) {
                rename(&mut field, names);
                let clean = names.get(&key).unwrap_or(&key);
                let mut name = clean.clone();
                for n in 2.. {
                    if !fields.contains_key(&name) {
                        break;
                    }
                    name = format!("{clean} {n}");
                }
                fields.insert(name, field);
            }
        }
        _ => {}
    }
}

fn replacement(rule: &str, secret: &str) -> String {
    format!("[proxy-redacted:{rule}:{}chars]", secret.len())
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

/// Each place of a secret is replaced; places that overlap are one. The whole text goes if a secret isn't in it
/// as such, because a part could stay.
fn without(text: &str, secrets: &BTreeMap<String, String>) -> String {
    let mut places = Vec::new();
    for (secret, rule) in secrets {
        let before = places.len();
        if !secret.is_empty() {
            places.extend(
                text.match_indices(secret.as_str())
                    .map(|(at, _)| (at, at + secret.len(), rule)),
            );
        }
        if places.len() == before {
            return WHOLE.into();
        }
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
        out += &text[last..start];
        out += &replacement(rule, &text[start..end]);
        last = end;
    }
    out + &text[last..]
}

/// Whether the provider refuses the request once this field changed: an identifier that another message refers
/// to, or reasoning that the provider signed or encrypted. A tool's arguments with the same names sit deeper.
fn must_stay(path: &[Step]) -> bool {
    use Step::{Index, Key};
    matches!(
        path,
        [Key("previous_response_id" | "conversation")]
            | [Key("conversation"), Key("id")]
            | [
                Key("input"),
                Index,
                Key("id" | "call_id" | "item_id" | "approval_request_id" | "encrypted_content")
            ]
            | [Key("messages"), Index, Key("tool_call_id")]
            | [Key("messages" | "input"), Index, Key("tool_calls"), Index, Key("id")]
            | [
                Key("messages" | "input"),
                Index,
                Key("content" | "thinking_blocks"),
                Index,
                Key("id" | "tool_use_id" | "signature" | "data")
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
        arguments[&key] = json!(false);
        arguments[format!("{key}x")] = json!([]);
        let (out, rules) = sent(&json!({"input": [{"arguments": arguments}]})).unwrap();
        let fields = out["input"][0]["arguments"].as_object().unwrap();
        assert!(!rules.is_empty() && !out.to_string().contains("planted"), "{out}");
        assert_eq!(
            fields.values().collect::<Vec<_>>(),
            [&json!(1), &json!(null), &json!(false), &json!([])]
        );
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
        let found = |all: &[&str]| all.iter().map(|s| ((*s).to_owned(), "r".to_owned())).collect();
        assert_eq!(
            without("x abcdefgh y", &found(&["cdefgh", "abcdef"])),
            "x [proxy-redacted:r:8chars] y"
        );
        assert_eq!(without("x abc y", &found(&["other"])), WHOLE);
        assert_eq!(without("x abc y", &found(&[""])), WHOLE);
    }
}
