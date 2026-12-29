//! Takes the secrets out of a request.
//!
//! Each round looks at every name and value, and then takes what it found out of the whole request, because a secret that
//! one place gives away can stand in another without a sign. A request is sent only after a round that found nothing.

use crate::{
    fault::{Fault, Result, Told},
    walk::{self, Fields, Visit},
};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{Scanner, ScannerConfig};
use serde_json::value::RawValue;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const WHOLE: &str = "[proxy-redacted: secret-content]";
/// After this many rounds that found something, a text with a secret goes as a whole.
const ROUNDS: usize = 3;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";
/// Our rule for AWS's answer for a secret parameter.
const PARAMETER: &str = "custom.nousergon-ssm-secure-string-response";
/// A shorter value goes only where its name tells. Elsewhere the same characters mean something else.
const SHORTEST: usize = 6;

pub struct Scan(Scanner);

pub struct Clean {
    pub body: Vec<u8>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// A value and the name of its field, or a name itself.
type Place = (Option<String>, String);

/// What a round looks at. Most requests repeat the same names and values, and each is looked at once.
#[derive(Default)]
struct Places {
    all: BTreeSet<Place>,
    /// AWS's answers for a parameter: a text in the order of AWS, and the value in it. Our rule needs the fields together.
    parameters: BTreeSet<(String, String)>,
}

impl Visit for Places {
    fn text(&mut self, name: Option<&str>, text: &str) -> Option<String> {
        self.all.insert((name.map(str::to_owned), text.to_owned()));
        None
    }

    fn object(&mut self, fields: &Fields) {
        let each = |wanted: &'static str| {
            let named = fields.0.iter().filter(move |(name, _)| name == wanted);
            named.filter_map(|(_, raw)| serde_json::from_str::<String>(raw.get()).ok())
        };
        for value in each("Value") {
            // The rule only wants a name. For the type and the value, each of a field that is there twice counts.
            for (name, kind) in each("Name")
                .take(1)
                .flat_map(|name| each("Type").map(move |kind| (name.clone(), kind)))
            {
                // A quote would end a text for the rule, so another sign takes its place.
                let [name, kind, plain] = [&name, &kind, &value].map(|text| text.replace(['"', '\\'], "_"));
                let text = format!(r#""Name": "{name}", "Type": "{kind}", "Value": "{plain}""#);
                self.parameters.insert((text, value.clone()));
            }
        }
    }
}

/// What one round found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// Values that are too short to go elsewhere, or that a rule found only together with their name.
    places: BTreeMap<Place, String>,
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
        let mut request = serde_json::from_slice::<&RawValue>(body)
            .told("the body")?
            .get()
            .to_owned();
        let (mut rules, mut marks) = (BTreeSet::new(), BTreeSet::from([WHOLE.to_owned()]));
        for round in 0..=ROUNDS {
            let mut places = Places::default();
            walk::json(&mut places, &mut Vec::new(), "", &request)?;
            let found = self.look(places, &marks)?;
            if found.secrets.is_empty() && found.places.is_empty() {
                let body = if round == 0 {
                    body.to_vec()
                } else {
                    request.into_bytes()
                };
                return Ok(Clean { body, rules });
            }
            rules.extend(found.secrets.values().chain(found.places.values()).cloned());
            // What is left can set off a rule again. Refusing would block the conversation for good.
            let whole = round + 1 >= ROUNDS;
            let mut out = TakeOut { found, whole, marks };
            if let Some(clean) = walk::json(&mut out, &mut Vec::new(), "", &request)? {
                request = clean;
            }
            marks = out.marks;
        }
        Err(Fault::new("a text that never scans clean"))
    }

    fn look(&self, places: Places, marks: &BTreeSet<String>) -> Result<Found> {
        // A mark that this request got is no secret, and must not set off a rule again. One that came with it is a text like
        // any other: it can hold anything.
        let unmarked = |text: &str| {
            marks
                .iter()
                .fold(text.to_owned(), |text, mark| text.replace(mark, "<>"))
        };
        let mut found = Found::default();
        for place in places.all {
            let (name, text) = &place;
            let line = name.as_ref().map(|name| format!("{name} = {text}"));
            for (secret, rule) in self.secrets(&unmarked(line.as_ref().unwrap_or(text)))? {
                let alone = assigned(&secret).filter(|part| text.contains(part)).map(str::to_owned);
                found.secrets.extend(alone.map(|part| (part, rule.clone())));
                // The name of a field is a place of its own, and what is in it alone is found there.
                if text.contains(&secret) {
                    found.secrets.insert(secret, rule);
                } else if name.as_ref().is_none_or(|name| !name.contains(&secret)) {
                    if text.chars().count() >= SHORTEST {
                        found.secrets.insert(text.clone(), rule.clone());
                    }
                    found.places.insert(place.clone(), rule);
                }
            }
        }
        for (text, value) in places.parameters {
            // Another finding in it is a finding of its own place.
            if self
                .secrets(&unmarked(&text))?
                .iter()
                .any(|(_, rule)| rule == PARAMETER)
            {
                found.secrets.insert(value, PARAMETER.into());
            }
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
            .filter(|(secret, rule)| !secret.is_empty() && !(rule == GUESS && is_model_name(secret)))
            .collect())
    }
}

struct TakeOut {
    found: Found,
    whole: bool,
    /// Each that it put somewhere.
    marks: BTreeSet<String>,
}

impl Visit for TakeOut {
    fn text(&mut self, name: Option<&str>, text: &str) -> Option<String> {
        if self
            .found
            .places
            .contains_key(&(name.map(str::to_owned), text.to_owned()))
        {
            return Some(WHOLE.into());
        }
        let mut places: Vec<_> = self
            .found
            .secrets
            .iter()
            .flat_map(|(secret, rule)| occurrences(text, secret).map(move |at| (at, at + secret.len(), rule)))
            .collect();
        if places.is_empty() {
            return None;
        }
        if self.whole {
            return Some(WHOLE.into());
        }
        // Places that overlap are one.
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
            let mark = format!("[proxy-redacted:{rule}:{}chars]", end - start);
            out += &text[last..start];
            out += &mark;
            self.marks.insert(mark);
            last = end;
        }
        Some(out + &text[last..])
    }
}

/// Also those that overlap: `aa` is twice in `aaa`.
fn occurrences(text: &str, secret: &str) -> impl Iterator<Item = usize> {
    let step = secret.chars().next().map_or(1, char::len_utf8);
    let mut from = 0;
    std::iter::from_fn(move || {
        let at = from + text.get(from..)?.find(secret)?;
        from = at + step;
        Some(at)
    })
}

/// Some rules take an assignment for the secret, with the name, and all that follows without a space. Elsewhere each value
/// can stand alone: up to where a list or a line of settings goes on, or all of it, if such a sign is a part of it.
fn assigned(secret: &str) -> impl Iterator<Item = &str> {
    let ends = |c: char| c.is_whitespace() || "\"',;&".contains(c);
    let after_name = |text: &'_ str| text.find(['=', ':']).map(|at| at + 1);
    let all = after_name(secret).map(|at| secret[at..].trim_matches(ends));
    let each = secret
        .split(ends)
        .filter_map(move |one| after_name(one).map(|at| &one[at..]));
    let first = all.and_then(|all| all.split(ends).next());
    all.into_iter()
        .chain(first)
        .chain(each)
        .filter(|part| part.chars().count() >= SHORTEST)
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
mod tests {
    use super::*;
    use serde_json::{Value, json};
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
        let body = r#"{"model": "m","temperature":0.10,"seed":12345678901234567890123,"messages":[{"role":"user","content":"a \"b\" \u00e9 {\"c\": [1, 2]}"}]}"#;
        let body = format!(" {body}\n");
        assert_eq!(SCAN.clean(body.as_bytes()).unwrap().body, body.as_bytes());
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
            (json!("FIXLoginId=abc&FIXPassword=winter-42"), "winter-42"),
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
    fn no_part_of_a_secret_stays_where_findings_overlap() {
        let secrets = ["cdefgh", "abcdef", "xyxy"].map(|secret| (secret.to_owned(), "r".to_owned()));
        let found = Found {
            secrets: secrets.into(),
            ..Default::default()
        };
        let mut out = TakeOut {
            found,
            whole: false,
            marks: BTreeSet::new(),
        };
        assert_eq!(out.text(None, "x abcdefgh y").unwrap(), "x [proxy-redacted:r:8chars] y");
        assert_eq!(out.text(None, "xyxyxy").unwrap(), "[proxy-redacted:r:6chars]");
        assert_eq!(out.text(None, "x abc y"), None);
        out.whole = true;
        assert_eq!(out.text(None, "x abcdef y").unwrap(), WHOLE);
    }

    #[test]
    fn a_secret_that_is_written_in_an_unusual_way_goes_too() {
        let escaped = format!("\\u0073{}", &key()[1..]);
        let parameter = r#"{"Name": "/a", "Type": "SecureString", "Value": "planted words", "Value": "x"}"#;
        for text in [
            json!(parameter).to_string(),
            parameter.to_owned(),
            json!(format!("[\"{escaped}\"]")).to_string(),
            json!(format!("got \"{escaped}\"")).to_string(),
            json!(format!("5\" wide \"{escaped}\"")).to_string(),
            json!({format!("[\"{escaped}\"]"): 1}).to_string(),
            json!(format!("got \"[] {{}} {escaped}\"")).to_string(),
            json!({format!("\"[] {escaped}\""): 1}).to_string(),
            json!(format!("[proxy-redacted:{}:9chars]", key())).to_string(),
            r#"{"Name": "\/a", "Type": "Secure\u0053tring", "Value": "planted words"}"#.to_owned(),
            json!([{"IbPassword = planted-9": 1}, "planted-9"]).to_string(),
        ] {
            let clean = SCAN.clean(format!(r#"{{"input": {text}}}"#).as_bytes()).unwrap().body;
            let clean = String::from_utf8(clean).unwrap();
            assert!(
                clean.contains("[proxy-redacted:") && !clean.contains("planted"),
                "{clean}"
            );
        }
    }

    #[test]
    fn only_the_secret_of_an_object_goes_and_no_field_is_lost() {
        let (out, rules) = sent(&json!({"input": {key(): 1}})).unwrap();
        let mark = out["input"].as_object().unwrap().keys().next().unwrap().clone();
        assert_eq!(rules.len(), 1);
        let (out, _) = sent(&json!({"input": {key(): 1, mark.clone(): 2}})).unwrap();
        assert_eq!(out["input"], json!({mark.clone(): 2, format!("{mark}+"): 1}));
        for value in ["plain words", ""] {
            let (out, _) =
                sent(&json!({"input": {"Name": key(), "Type": "String", "Value": value}, "n": "ab"})).unwrap();
            assert_eq!(
                out,
                json!({"input": {"Name": mark, "Type": "String", "Value": value}, "n": "ab"})
            );
        }
    }

    #[test]
    fn a_short_value_goes_only_where_its_name_tells() {
        let request =
            json!({"n": 12345, "input": [{"role": "user", "arguments": {"IbLoginId": "user", "IbPassword": 12345}}]});
        let (out, _) = sent(&request).unwrap();
        let expected =
            json!({"n": 12345, "input": [{"role": "user", "arguments": {"IbLoginId": WHOLE, "IbPassword": WHOLE}}]});
        assert_eq!(out, expected);
    }
}
