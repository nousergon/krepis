//! Takes the secrets out of a request.
//!
//! Each round looks at every name and value, and then takes what it found out of the whole request, because a secret that
//! one place gives away can stand in another without a sign. A request is sent only after a round that found nothing.

use crate::{
    fault::{Fault, Result, Told},
    walk::{self, ALL_OF_IT, Cut, Fields, Visit},
};
use aho_corasick::{Anchored, automaton::Automaton, nfa::contiguous::NFA};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{Scanner, ScannerConfig};
use serde_json::value::RawValue;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashSet},
    hash::{BuildHasher, RandomState},
    sync::Arc,
};

pub const WHOLE: &str = "[proxy-redacted: secret-content]";
/// After this many rounds that found something, a text with a secret goes as a whole.
const ROUNDS: usize = 4;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";
/// Our rule for AWS's answer for a secret parameter.
const PARAMETER: &str = "custom.nousergon-ssm-secure-string-response";
/// A shorter value goes only where its name tells. Elsewhere the same characters mean something else.
const SHORTEST: usize = 6;
/// No rule looks further back from a value than this.
const LONGEST_NAME: usize = 256;

pub struct Scan(Scanner);

pub struct Clean {
    pub body: Vec<u8>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// A value and the name of its field, or a name itself.
type Place = (Option<String>, String);

/// What one round found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// Values that are too short to go elsewhere, or that a rule found only together with their name.
    places: BTreeMap<Place, String>,
}

/// What stands in the place of a secret while the rounds go on: `<7~2>`, where nothing in this request reads `<7~`. So
/// nothing that came with it is taken for one, and JSON needs no escape for it.
#[derive(Default)]
struct Marks {
    begin: String,
    /// By number: what stands there in the end.
    shown: Vec<String>,
}

impl Marks {
    fn put(&mut self, shown: String) -> String {
        let known = self.shown.iter().position(|one| *one == shown);
        let number = known.unwrap_or_else(|| {
            self.shown.push(shown);
            self.shown.len() - 1
        });
        format!("{}{number}>", self.begin)
    }

    fn replaced<'a>(&self, text: &'a str, by: impl Fn(&'_ Self, usize) -> &'_ str) -> Cow<'a, str> {
        if self.shown.is_empty() || !text.contains(&self.begin) {
            return text.into();
        }
        let mut parts = text.split(&self.begin);
        let mut out = parts.next().unwrap_or("").to_owned();
        for part in parts {
            let (number, rest) = part.split_once('>').unwrap_or(("", part));
            out += number.parse().map_or("", |number| by(self, number));
            out += rest;
        }
        out.into()
    }

    fn shown<'a>(&self, text: &'a str) -> Cow<'a, str> {
        self.replaced(text, |marks, number| marks.shown.get(number).map_or("", String::as_str))
    }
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
        // Each secret stays known to the end, also when the place that gave it away is clean.
        let (mut known, mut marks) = (Found::default(), Marks::default());
        for round in 0..2 * ROUNDS {
            let mut look = Look {
                scan: self,
                marks: &marks,
                seen: HashSet::new(),
                hashers: Default::default(),
                taken: BTreeSet::new(),
                found: Found::default(),
            };
            // The walk itself also takes out what it can't read to the end.
            let unread = walk::json(&mut look, &mut Vec::new(), "", &request)?.is_some();
            let (found, taken) = (look.found, look.taken);
            let clean = !unread && found.secrets.is_empty() && found.places.is_empty();
            if round == 0 {
                if clean {
                    return Ok(Clean {
                        body: body.to_vec(),
                        rules: BTreeSet::new(),
                    });
                }
                let free = (0..).find(|number| !taken.contains(number)).unwrap_or(0);
                marks.begin = format!("<{free}~");
            }
            known.secrets.extend(found.secrets);
            known.places.extend(found.places);
            // What is left can set off a rule again. Refusing would block the conversation for good.
            let mut out = TakeOut::new(known, round >= ROUNDS, marks)?;
            let new = walk::json(&mut out, &mut Vec::new(), "", &request)?;
            (known, marks) = (out.known, out.marks);
            match new {
                Some(new) => request = new,
                None if clean => {
                    return Ok(Clean {
                        body: marks.shown(&request).into_owned().into_bytes(),
                        rules: known.secrets.into_values().chain(known.places.into_values()).collect(),
                    });
                }
                None => {}
            }
        }
        Err(Fault::new("a text that never scans clean"))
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

struct Look<'a> {
    scan: &'a Scan,
    marks: &'a Marks,
    /// Most requests repeat the same names and values, and each is looked at once.
    seen: HashSet<[u64; 2]>,
    hashers: [RandomState; 2],
    /// The numbers that no mark may begin with, because the request has them between a `<` and a `~`.
    taken: BTreeSet<u64>,
    found: Found,
}

impl Look<'_> {
    /// What the rules find. A mark is no secret, and must not set off a rule again.
    fn secrets(&self, text: &str) -> Result<Vec<(String, String)>> {
        match self.marks.replaced(text, |_, _| "<>") {
            Cow::Borrowed(text) => self.scan.secrets(text),
            // One can stand in quotes, for a list or an object.
            Cow::Owned(text) => self.scan.secrets(&text.replace("\"<>\"", "<>")),
        }
    }
}

impl Visit for Look<'_> {
    fn text(&mut self, name: Option<&str>, text: &str) -> Result<Vec<Cut>> {
        let name = name.map(end_of_name);
        if !self
            .seen
            .insert(self.hashers.each_ref().map(|by| by.hash_one((name, text))))
        {
            return Ok(Vec::new());
        }
        let numbers = text
            .split('~')
            .filter_map(|before| before.rsplit_once('<')?.1.parse::<u64>().ok());
        self.taken.extend(numbers);
        let line = name.map_or_else(|| text.into(), |name| Cow::from(format!("{name} = {text}")));
        for (secret, rule) in self.secrets(&line)? {
            // The rule's match is all three fields, and only the last is the secret.
            let secret = if rule == PARAMETER {
                last_text(text, &secret).into()
            } else {
                secret
            };
            for alone in assigned(&secret).filter(|part| text.contains(part)) {
                self.found.secrets.insert(alone.into(), rule.clone());
            }
            // The name of a field is a place of its own, and what is in it alone is found there.
            if text.contains(&secret) {
                self.found.secrets.insert(secret, rule);
            } else if name.is_none_or(|name| !name.contains(&secret)) {
                if text.chars().count() >= SHORTEST {
                    self.found.secrets.insert(text.into(), rule.clone());
                }
                self.found.places.insert((name.map(Into::into), text.into()), rule);
            }
        }
        Ok(Vec::new())
    }

    /// Our rule for AWS's answer needs three fields together, in the order of AWS.
    fn object(&mut self, fields: &Fields) -> Result<bool> {
        let answer = Answer::new(fields);
        if let ([name], [kind], [value]) = (&answer.names[..], &answer.kinds[..], &answer.values[..]) {
            // A quote would end a text for the rule, so another sign takes its place.
            let [name, kind, plain] = [name, kind, value].map(|text| text.replace(['"', '\\'], "_"));
            let found = self.secrets(&format!(r#""Name": "{name}", "Type": "{kind}", "Value": "{plain}""#))?;
            // Another finding in it is a finding of its own place.
            if !found.iter().any(|(_, rule)| rule == PARAMETER) {
                return Ok(false);
            }
        } else if !answer.is_ambiguous() {
            return Ok(false);
        }
        let long = answer.values.iter().filter(|value| value.chars().count() >= SHORTEST);
        self.found
            .secrets
            .extend(long.map(|value| (value.clone(), PARAMETER.into())));
        Ok(answer.is_ambiguous())
    }
}

/// The fields of AWS's answer for a parameter. What isn't a text stands here as it is written.
struct Answer {
    names: Vec<String>,
    kinds: Vec<String>,
    values: Vec<String>,
}

impl Answer {
    fn new(fields: &Fields) -> Self {
        let each = |wanted: &str| {
            let named = fields.0.iter().filter(|field| field.name == wanted);
            named.map(|field| walk::read(field.value.get())).collect()
        };
        Self {
            names: each("Name"),
            kinds: each("Type"),
            values: each("Value"),
        }
    }

    /// One of them is there twice, and which one counts depends on the reader.
    fn is_ambiguous(&self) -> bool {
        let counts = [&self.names, &self.kinds, &self.values].map(Vec::len);
        !counts.contains(&0) && counts != [1; 3]
    }
}

fn end_of_name(name: &str) -> &str {
    let from = name.len().saturating_sub(LONGEST_NAME);
    let from = (from..).find(|at| name.is_char_boundary(*at)).unwrap_or(0);
    &name[from..]
}

struct TakeOut {
    /// All that are known at once, in their order.
    secrets: NFA,
    rules: Vec<String>,
    known: Found,
    whole: bool,
    marks: Marks,
}

impl TakeOut {
    fn new(known: Found, whole: bool, marks: Marks) -> Result<Self> {
        Ok(Self {
            rules: known.secrets.values().cloned().collect(),
            secrets: NFA::new(known.secrets.keys()).told("the secrets")?,
            known,
            whole,
            marks,
        })
    }

    /// Where the secrets are, in order and none in another. Two that overlap are one.
    fn secrets_in(&self, text: &str) -> Result<Vec<Cut>> {
        let mut state = self.secrets.start_state(Anchored::No).told("the secrets")?;
        let mut out: Vec<(usize, usize, usize)> = Vec::new();
        for (at, byte) in text.bytes().enumerate() {
            state = self.secrets.next_state(Anchored::No, state, byte);
            if !self.secrets.is_match(state) {
                continue;
            }
            // Of those that end here, the first is the longest, and the others are in it.
            let secret = self.secrets.match_pattern(state, 0);
            let end = at + 1;
            let mut one = (end - self.secrets.pattern_len(secret), end, secret.as_usize());
            while let Some(last) = out.pop_if(|last| one.0 < last.1) {
                one = (one.0.min(last.0), end, last.2);
            }
            out.push(one);
        }
        let ruled = out
            .into_iter()
            .map(|(from, to, secret)| (from, to, self.rules[secret].clone()));
        Ok(ruled.collect())
    }
}

impl Visit for TakeOut {
    fn object(&mut self, fields: &Fields) -> Result<bool> {
        Ok(Answer::new(fields).is_ambiguous())
    }

    fn text(&mut self, name: Option<&str>, text: &str) -> Result<Vec<Cut>> {
        let place = (name.map(|name| end_of_name(name).into()), text.into());
        let found = self.secrets_in(text)?;
        if self.known.places.contains_key(&place) || self.whole && !found.is_empty() {
            return Ok(vec![(0, text.len(), ALL_OF_IT.into())]);
        }
        Ok(found)
    }

    fn whole(&self) -> bool {
        self.whole
    }

    fn mark(&mut self, rule: &str, bytes: usize) -> String {
        self.marks.put(if rule == ALL_OF_IT {
            WHOLE.into()
        } else {
            format!("[proxy-redacted:{rule}:{bytes}chars]")
        })
    }

    fn shown(&self, text: &str) -> String {
        self.marks.shown(text).into_owned()
    }
}

/// The last text in this part of the JSON, to its real end: the rule stops at a quote with a backslash before it.
fn last_text<'a>(json: &'a str, part: &'a str) -> &'a str {
    let value = part.rsplit('"').nth(1).unwrap_or(part);
    let Some(at) = json.find(part) else {
        return value;
    };
    let rest = &json[at + part.len() - 1 - value.len()..];
    let mut escaped = false;
    let end = rest.find(|c| {
        let ends = c == '"' && !escaped;
        escaped = c == '\\' && !escaped;
        ends
    });
    &rest[..end.unwrap_or(rest.len())]
}

/// Some rules take an assignment for the secret, with the name, and all that follows without a space. Elsewhere each value
/// can stand alone: what is in quotes, up to where a list or a line of settings goes on, up to the next name, or all of it.
fn assigned(secret: &str) -> impl Iterator<Item = &str> {
    let ends = |c: char| c.is_whitespace() || "\"',;&".contains(c);
    let mut out = Vec::new();
    // Where the value of the last name begins, and where the part before this one ended. The first can have its name
    // before the secret.
    let (mut value, mut before, mut named) = (0, 0, false);
    let mut at = 0;
    if !secret.contains(char::is_whitespace) {
        out.extend(secret.split(ends).next());
    }
    for part in secret.split(ends) {
        if let Some(sign) = part.find(['=', ':']).map(|sign| at + sign + 1) {
            out.extend([&secret[value..before], &secret[sign..at + part.len()]]);
            if !named {
                out.push(&secret[sign..]);
            }
            (value, named) = (sign, true);
        }
        before = at + part.len();
        at = before + secret[before..].chars().next().map_or(0, char::len_utf8);
    }
    out.push(&secret[value..]);
    for quote in ['"', '\''] {
        let mut parts = secret.split(quote);
        let mut last = parts.next().unwrap_or("");
        for part in parts {
            if last.ends_with(['=', ':']) {
                out.push(part);
            }
            last = part;
        }
    }
    let alone = out.into_iter().map(move |value| value.trim_matches(ends));
    alone.filter(|value| value.chars().count() >= SHORTEST)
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
            ("db_password: ", "q7Zp2Lx9Vb4N$winter42".into()),
            // Its rule names the group that is the secret; the first one is only the word "token".
            ("sonar_token = ", "q7zp2lx9vb4nc8rt".repeat(3)[..40].to_owned()),
        ] {
            let (out, _) = sent(&json!({"input": format!("x {before}{secret} y")})).unwrap();
            assert!(!out.to_string().contains(&secret), "{out}");
        }
        let (out, _) =
            sent(&json!({"input": r#"{"Name": "/a", "Type": "SecureString", "Value": "winter99\"q7Zp2"#})).unwrap();
        assert!(!out.to_string().contains("q7Zp2"), "{out}");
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
        let marks = Marks {
            begin: "<0~".into(),
            ..Default::default()
        };
        let mut out = TakeOut::new(found, false, marks).unwrap();
        let sent = |out: &mut TakeOut, text: &str| {
            let new = walk::json(out, &mut Vec::new(), "", &json!(text).to_string()).unwrap()?;
            serde_json::from_str::<String>(&out.shown(&new)).ok()
        };
        assert_eq!(sent(&mut out, "x abcdefgh y").unwrap(), "x [proxy-redacted:r:8chars] y");
        assert_eq!(sent(&mut out, "xyxyxy").unwrap(), "[proxy-redacted:r:6chars]");
        assert_eq!(sent(&mut out, "x abc y"), None);
        // Escapes that aren't JSON's, a sign of two units and escapes inside escapes: only the secret goes.
        let written = r"\d \ud83d\ude00 \n ab\u0063def \\\\ \\u0061bcdef é";
        let expected = r"\d \ud83d\ude00 \n [proxy-redacted:r:11chars] \\\\ [proxy-redacted:r:12chars] é";
        assert_eq!(sent(&mut out, written).unwrap(), expected);
        let deep = format!("{}u0061bcdef", "\\".repeat(512));
        assert_eq!(sent(&mut out, &deep).unwrap(), WHOLE);
        out.whole = true;
        assert_eq!(sent(&mut out, "x abcdef y").unwrap(), WHOLE);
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
            json!(format!("5\" C:\\temp \"{escaped}\"")).to_string(),
            json!({format!("5\" C:\\temp \"{escaped}\""): 1}).to_string(),
            json!(format!("cut off {}", json!(format!("\"{escaped}")))).to_string(),
            r#"{"Name": "label", "Name": "/a", "Type": "SecureString", "Value": "planted words"}"#.to_owned(),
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
        assert_eq!(out["input"], json!({mark.clone(): 2, format!("{mark}+1"): 1}));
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
    fn a_text_that_reads_like_a_mark_hides_nothing_and_stays() {
        let text = "a <0~0> b ~~~~ <1~0> <2~ c";
        let deep = "\\".repeat(512);
        assert_eq!(sent(&json!({"input": deep})).unwrap().0, json!({"input": WHOLE}));
        let request = json!({"input": [text, {"IbLoginId": format!("{WHOLE}planted-8")}, format!("<3~{}>", key())]});
        let (out, _) = sent(&request).unwrap();
        assert_eq!(
            (&out["input"][0], &out["input"][1]["IbLoginId"]),
            (&json!(text), &json!(WHOLE))
        );
        assert!(!out.to_string().contains("planted"), "{out}");
    }

    #[test]
    fn each_value_of_an_assignment_is_a_secret_of_its_own() {
        for (line, value) in [
            ("IbLoginId=x;IbPassword=\"winter42\"", "winter42"),
            ("IbLoginId=x;IbPassword=\"win;ter42\"", "win;ter42"),
            ("IbLoginId=x;IbPassword=win;ter42;FIXLoginId=y", "win;ter42"),
            ("IbLoginId=x;IbPassword=win=ter42,b", "win=ter42"),
            ("password=q7Zp2Lx9Vb4N$winter42;mode=debug", "q7Zp2Lx9Vb4N$winter42"),
            ("password=q7Zp2Lx9;Vb4N$winter42;mode=debug", "q7Zp2Lx9;Vb4N$winter42"),
            ("password=q7Zp2=Lx9Vb4N$winter42,debug", "q7Zp2=Lx9Vb4N$winter42"),
        ] {
            let (out, _) = sent(&json!({"input": [line, format!("so {value} it is")]})).unwrap();
            assert!(!out["input"][1].as_str().unwrap().contains(value), "{out}");
        }
    }

    #[test]
    fn each_value_goes_where_aws_answers_a_field_twice() {
        let answer = r#"{"Name": "/a", "Type": "SecureString", "Value": "planted words ~~", "Value": "90210"}"#;
        let (out, _) = sent(&json!({"input": [answer, "~~old~~ 90210 <0~"]})).unwrap();
        assert_eq!(out["input"], json!([format!("\"{WHOLE}\""), "~~old~~ 90210 <0~"]));
        let answer = answer.replace("\"90210\"", "90210");
        assert!(!sent(&json!({"input": answer})).unwrap().0.to_string().contains("90210"));
    }

    #[test]
    fn a_secret_that_holds_a_list_with_another_goes_as_a_whole() {
        let answer = |value: &str| json!({"Name": "/a", "Type": "SecureString", "Value": value});
        let long = "planted PIN 4321 [12345678]";
        let escaped = json!(long).to_string().replace('[', "\\u005b");
        let request =
            json!({"input": [answer("12345678"), answer(long), format!("a {long} b"), escaped, "[12345678]"]});
        let (out, _) = sent(&request).unwrap();
        let text = out.to_string();
        assert!(
            !text.contains("4321") && !text.contains("planted") && !text.contains("12345678"),
            "{text}"
        );
        let request = json!({"input": [{"IbPassword": "winter-99"}, {"IbPassword": "a planted [\"winter-99\"] b"}]});
        assert_eq!(sent(&request).unwrap().0["input"][1], json!({"IbPassword": WHOLE}));
        for (secret, arguments) in [
            ("12345678,87654321", r#"{"codes":[12345678,87654321],"n":1}"#),
            ("[12345678]", r#"{"codes":[12345678]}"#),
        ] {
            let (out, _) = sent(&json!({"input": [answer(secret), answer("12345678"), arguments]})).unwrap();
            let arguments = out["input"][2].as_str().unwrap();
            assert!(serde_json::from_str::<Value>(arguments).is_ok() && !arguments.contains("87654321"));
        }
        // A number in a list becomes a text, so that a tool's arguments stay JSON.
        assert!(serde_json::from_str::<Value>(out["input"][4].as_str().unwrap()).is_ok());
    }

    #[test]
    fn a_tools_arguments_stay_json_and_keep_what_is_no_secret() {
        let answer = |value: &str| json!({"Name": "/a", "Type": "SecureString", "Value": value});
        let arguments = json!({"got": answer("planted words"), "path": "a.py", "kind": "SecureString"}).to_string();
        let (out, _) = sent(&json!({"input": [arguments, "a SecureString"]})).unwrap();
        let now: Value = serde_json::from_str(out["input"][0].as_str().unwrap()).unwrap();
        assert_eq!((&now["path"], &now["kind"]), (&json!("a.py"), &json!("SecureString")));
        assert!(!out.to_string().contains("planted") && out["input"][1] == "a SecureString");
        // A secret that is JSON with the space around it.
        for secret in ["{\"a\":\"planted\"}\n", "\n[\"planted\"]"] {
            let (out, _) = sent(&json!({"input": [answer(secret), secret, {"IbPassword": secret}]})).unwrap();
            assert!(!out.to_string().contains("planted"));
            for text in [&out["input"][1], &out["input"][2]["IbPassword"]] {
                assert_eq!(serde_json::from_str::<Value>(text.as_str().unwrap()).unwrap(), WHOLE);
            }
        }
    }

    #[test]
    fn a_text_that_goes_as_a_whole_still_gives_its_secrets_away() {
        let answer = r#"{"Value": "planted words", "Type": "SecureString", "Name": "/a"}"#;
        let deep = format!("{} {answer} {}", "\\".repeat(512), json!(answer));
        let (out, _) = sent(&json!({"input": [deep, "try planted words"]})).unwrap();
        assert!(!out.to_string().contains("planted"), "{out}");
    }

    #[test]
    fn half_an_emoji_does_not_stop_a_request_or_change_a_name() {
        let names = r#"{"\ud83d":1,"\\ud83d":2,"IbPassword":"planted-9"}"#;
        let clean = String::from_utf8(SCAN.clean(names.as_bytes()).unwrap().body).unwrap();
        assert!(clean.starts_with(r#"{"\ud83d":1,"\\ud83d":2,"#) && !clean.contains("planted"));
        let body = |id: &str| format!(r#"{{"input": "{{\"a \\ud83d\": \"b \\ud83d\", \"IbLoginId\": \"{id}\"}}"}}"#);
        let same = body("").replace(r#", \"IbLoginId\": \"\""#, "");
        assert_eq!(SCAN.clean(same.as_bytes()).unwrap().body, same.as_bytes());
        let clean = String::from_utf8(SCAN.clean(body("planted-9").as_bytes()).unwrap().body).unwrap();
        assert!(clean.contains("ud83d") && !clean.contains("planted"), "{clean}");
    }

    #[test]
    fn a_request_of_many_small_values_does_not_use_up_the_memory() {
        let name = "n".repeat(1 << 20);
        let (out, _) = sent(&json!({"input": {name: (0..20_000).collect::<Vec<_>>()}})).unwrap();
        assert!(out["input"].is_object());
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
