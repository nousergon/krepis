//! Random requests, because the ways to write a secret into JSON are too many to think of each.

use crate::{
    rules,
    scan::{Scan, WHOLE},
    walk::{self, Fields},
};
use kingfisher_rules::RulesDatabase;
use serde_json::{Map, Value, json, value::RawValue};
use std::time::{Duration, Instant};

/// Each is given away by the last part of every request, and holds a part that stands nowhere else.
/// None starts with a letter that a backslash before it would turn into another sign, as in `\t`.
const SECRETS: [(&str, &str); 9] = [
    ("winter~4<2", "winter"),
    ("dra;der\\77", "dra;"),
    ("p\"q\"rst~u", "rst~"),
    ("abcabcabc", "abcabc"),
    ("abcabc~abcabcx", "abcabc"),
    ("zz9 [\"abcabcabc\"] {q} 7", "zz9"),
    ("[55555678]", "55555678"),
    ("55555678,87654321", "87654321"),
    ("q7Zp2Lx9Vb4N$winter42", "$"),
];
const PLAIN: &[&str] = &[
    " hello ",
    " path/to ",
    "5\" C:\\temp ",
    "12345",
    " x=1;y=2 ",
    "name",
    "~~~~",
    "<0~0>",
    "<1~",
    "<2~7>",
    "<>",
    WHOLE,
    "[proxy-redacted:r:8chars]",
    "\"",
    "{",
    "[",
    "]",
    "}",
    "{}",
    "[]",
    ",",
    ":",
    "\n",
    "\\\\",
    "\\n",
    "é",
    "😀",
    "\\ud83d",
];

/// Xorshift: the same requests in each run.
struct Random(u64);

impl Random {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % end
    }

    fn one_of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }

    fn text(&mut self, depth: usize) -> String {
        let piece = |random: &mut Self| match random.below(9) {
            0 | 1 => format!(" {} ", random.one_of(&SECRETS).0),
            2 => random.one_of(&SECRETS).0.into(),
            3 if depth < 3 => random.value(depth + 1).to_string(),
            4 if depth < 3 => {
                let inner = random.text(depth + 1);
                random.escaped(&inner)
            }
            _ => random.one_of(PLAIN).into(),
        };
        (0..self.below(7)).map(|_| piece(self)).collect()
    }

    fn escaped(&mut self, text: &str) -> String {
        let quoted = json!(text).to_string();
        let sign = |random: &mut Self, sign: char| match sign {
            '\0'..='\x1f' => format!("\\u{:04x}", u32::from(sign)),
            '\0'..='\u{ffff}' if random.below(3) == 0 => format!("\\u{:04x}", u32::from(sign)),
            '"' | '\\' => format!("\\{sign}"),
            _ => sign.into(),
        };
        match self.below(3) {
            0 => quoted,
            1 => quoted[1..quoted.len() - 1].into(),
            _ => text.chars().map(|one| sign(self, one)).collect(),
        }
    }

    /// An object as a text, in which a field can be there twice.
    fn answer(&mut self, depth: usize) -> String {
        let field = |random: &mut Self| {
            let name = random.one_of(&["Name", "Type", "Value", "Value", "IbPassword", "a", "b"]);
            let value = match name {
                "Name" => "/a".into(),
                "Type" => "SecureString".into(),
                _ if random.below(2) == 0 => random.one_of(&SECRETS).0.into(),
                _ => random.text(depth + 1),
            };
            format!("{}:{}", json!(name), json!(value))
        };
        let fields: Vec<_> = (0..self.below(6)).map(|_| field(self)).collect();
        let space = self.one_of(&["", "", "\n"]);
        format!("{space}{{{}}}{space}", fields.join(","))
    }

    fn value(&mut self, depth: usize) -> Value {
        match self.below(8) {
            0 | 1 if depth < 4 => (0..self.below(4)).map(|_| self.value(depth + 1)).collect(),
            2 | 3 if depth < 4 => {
                let field = |random: &mut Self| {
                    let name = random.one_of(&["a", "b", "IbPassword", "FIXLoginId", "Value", ""]);
                    let name = if name.is_empty() { random.text(3) } else { name.into() };
                    (name, random.value(depth + 1))
                };
                (0..self.below(4)).map(|_| field(self)).collect::<Map<_, _>>().into()
            }
            4 => self.answer(depth).into(),
            5 => self
                .one_of(&["[55555678,87654321]", r#"{"codes":[55555678,87654321],"n":1}"#])
                .into(),
            6 => self.below(100_000).into(),
            _ => self.text(depth).into(),
        }
    }
}

/// The same fields are there, also one that is there twice, and a text that was JSON still is. A mark in quotes can
/// stand for an object or a list.
fn same_shape(old: &str, new: &str) -> bool {
    let same = |old: Vec<&RawValue>, new: Vec<&RawValue>| {
        old.len() == new.len() && old.iter().zip(new).all(|(old, new)| same_shape(old.get(), new.get()))
    };
    let list = |json| serde_json::from_str(json).unwrap();
    match (&old[..1], &new[..1]) {
        ("[", "[") => same(list(old), list(new)),
        ("{", "{") => {
            let [old, new] = [old, new].map(|json| serde_json::from_str::<Fields>(json).unwrap().0);
            let [old, new] = [old, new].map(|fields| fields.iter().map(|field| field.value).collect());
            same(old, new)
        }
        ("[" | "{", _) => new.starts_with("\"[proxy-redacted:"),
        ("\"", _) => {
            let (old, new) = (walk::read(old), walk::read(new));
            match serde_json::from_str::<&RawValue>(&old) {
                Ok(old) if old.get().starts_with(['{', '[']) => {
                    serde_json::from_str::<&RawValue>(&new).is_ok_and(|new| same_shape(old.get(), new.get()))
                }
                _ => true,
            }
        }
        _ => true,
    }
}

/// Runs for the seconds in ROUTER_RANDOM_SECONDS, from the seed in ROUTER_RANDOM_SEED.
#[test]
fn a_random_request_is_sent_without_any_part_of_its_secrets() {
    let given = |name: &str, or: u64| std::env::var(name).map_or(or, |text| text.parse().unwrap());
    let (seconds, seed) = (given("ROUTER_RANDOM_SECONDS", 10), given("ROUTER_RANDOM_SEED", 1));
    let scan = Scan::new(RulesDatabase::from_rule_collection(rules::all().unwrap()).unwrap());
    let key = format!("sk-ant-{}-{}", "api03", "planted".repeat(3));
    let start = Instant::now();
    let mut number = seed << 32;
    while start.elapsed() < Duration::from_secs(seconds) {
        number += 1;
        let mut random = Random(number.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let secrets = SECRETS.iter().map(|(secret, _)| *secret).chain([key.as_str()]);
        let request = json!({"messages": random.value(0), "input": [random.text(0), format!(" {key} ")],
            "tells": secrets.map(|secret| json!({"IbPassword": secret})).collect::<Value>()});
        let sent = scan
            .clean(request.to_string().as_bytes())
            .unwrap_or_else(|fault| panic!("{fault}: {request}"));
        let mut sent = String::from_utf8(sent.body).unwrap();
        assert!(same_shape(&request.to_string(), &sent), "{request}\n{sent}");
        loop {
            let mut parts = SECRETS.iter().map(|(_, part)| *part).chain(["planted"]);
            assert_eq!(parts.find(|part| sent.contains(part)), None, "{request}\n{sent}");
            let read = walk::read(&sent);
            if read == sent {
                break;
            }
            sent = read;
        }
    }
}
