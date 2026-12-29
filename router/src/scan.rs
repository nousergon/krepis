//! Takes the secrets out of a request, as `krepis.session_dlp.redact_request` does for LiteLLM: each text is scanned with
//! the name of its field, and what a rule calls a secret is replaced in every text of the request, until a scan finds
//! nothing. Beyond that it looks at the names of fields, at numbers, and at a text as it reads without its escapes.

use crate::fault::{Fault, Result, Told};
use aho_corasick::{Anchored, automaton::Automaton, nfa::contiguous::NFA};
use kingfisher_rules::RulesDatabase;
use kingfisher_scanner::{ScanAborted, ScanControl, Scanner, ScannerConfig};
use serde::{
    Deserialize,
    de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ops::Range,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

/// The scan of a request reads every value with its field's name, which can make it much longer than the request.
const LONGEST_SCAN: usize = 32 << 20;
/// For one request. A password that fills one takes 30 seconds, and hundreds of thousands of them much longer.
const LONGEST_TIME: Duration = Duration::from_secs(120);
/// A tool's output can hold JSON that holds JSON.
const ESCAPED: usize = 3;
/// Each value is scanned behind the name of its field, so a longer name would cost too much time.
const LONGEST_NAME: usize = 1000;
/// What the memory of a value takes beside its text, as if its text were so much longer.
const EACH: usize = 20;
/// The rule that takes any random-looking text for a key. gitleaks' own form of it still sees everything.
const GUESS: &str = "betterleaks.generic-api-key";

/// What both routers follow.
#[derive(Deserialize)]
struct Redaction {
    /// After this many scans that found something, a text with a secret goes as a whole.
    attempts: usize,
    unchanged: HashSet<String>,
    /// In the place of a secret, with `{rule}` and `{length}`.
    mark: String,
    /// In the place of a whole text.
    whole: String,
}

impl Redaction {
    /// How each mark begins.
    fn begin(&self) -> &str {
        self.mark.split('{').next().unwrap_or("")
    }
}

#[allow(clippy::expect_used)] // it is a part of the program, and each test reads it
static REDACTION: LazyLock<Redaction> = LazyLock::new(|| {
    toml::from_str(include_str!("../../src/krepis/dlp_config/redaction.toml")).expect("redaction.toml")
});

pub struct Scan(Scanner);

pub struct Clean {
    pub body: Vec<u8>,
    /// The rules that found something.
    pub rules: BTreeSet<String>,
}

/// What stands in the place of each secret or whole text. No two have the same, and none has one that came with the
/// request, so that two names stay two.
#[derive(Default)]
struct Marks {
    /// By what it hides.
    put: HashMap<String, String>,
    /// How many there are of each before a number makes them differ.
    alike: HashMap<String, usize>,
    came: HashSet<String>,
    /// All in `put`.
    placed: HashSet<String>,
}

impl Marks {
    fn new(request: &str) -> Self {
        let mut came = HashSet::new();
        // One more, because the request itself is JSON.
        for (read, _) in readings(request.into(), ESCAPED + 1) {
            let marks = read
                .split(REDACTION.begin())
                .skip(1)
                .filter_map(|rest| rest.split_once(']'));
            came.extend(marks.map(|(inside, _)| format!("{}{inside}]", REDACTION.begin())));
        }
        Self {
            came,
            ..Default::default()
        }
    }

    fn of(&mut self, hidden: &str, mark: &str) -> String {
        if let Some(mark) = self.put.get(hidden) {
            return mark.clone();
        }
        let number = self.alike.entry(mark.into()).or_default();
        let mark = loop {
            *number += 1;
            let mark = match number {
                1 => mark.into(),
                _ => format!("{} {number}]", mark.trim_end_matches(']')),
            };
            if !self.came.contains(&mark) {
                break mark;
            }
        };
        self.put.insert(hidden.into(), mark.clone());
        self.placed.insert(mark.clone());
        mark
    }

    /// Whether a finding at this place of a text is in one that was put here. It can set off a rule again, but holds
    /// nothing of the request.
    fn have(&self, text: &str, at: &Range<usize>) -> bool {
        // Names of rules are short, so none is longer than this.
        let near = at.start.saturating_sub(200);
        let begin = text.as_bytes()[near..=at.start].iter().rposition(|b| *b == b'[');
        let mark = begin.and_then(|begin| {
            text[near + begin..]
                .split_inclusive(']')
                .next()
                .map(|mark| (near + begin, mark))
        });
        // A backslash behind it can belong to a quote.
        let end = at.start + text[at.clone()].trim_end_matches('\\').len();
        mark.is_some_and(|(begin, mark)| end <= begin + mark.len() && self.placed.contains(mark))
    }
}

/// The text to scan: a value behind the name of its field, or a name.
type Line = String;

/// What one scan of the request found.
#[derive(Default)]
struct Found {
    /// Each secret, and its rule.
    secrets: BTreeMap<String, String>,
    /// Those that have to go as a whole, because the secret is only partly in it.
    whole: HashSet<Line>,
}

impl Scan {
    pub fn new(rules: RulesDatabase) -> Self {
        let config = ScannerConfig {
            enable_dedup: false,
            ..Default::default()
        };
        Self(Scanner::with_config(Arc::new(rules), config))
    }

    /// The request without its secrets. An error says why it must not be sent, and never holds a secret.
    pub fn clean(&self, body: &[u8]) -> Result<Clean> {
        let body = std::str::from_utf8(body).told("the body")?;
        let mut request: Value = match serde_json::from_str(body) {
            Err(_) => serde_json::from_str(&without_half_signs(body)).told("the body")?,
            Ok(request) => request,
        };
        // What is sent is written anew from what was scanned, so nothing is sent that only another reader would see. And
        // no field is lost, such as the first of two with one name.
        if quotes(&request.to_string()) != quotes(body) {
            return Err(Fault::new("a field that is there twice or can't be read"));
        }
        let limit = ScanControl::default().with_deadline(Instant::now() + LONGEST_TIME);
        let (mut rules, mut marks) = (BTreeSet::new(), Marks::new(&request.to_string()));
        for round in 0..2 * REDACTION.attempts {
            let found = self.look(&mut request, &marks, &limit)?;
            if found.secrets.is_empty() && found.whole.is_empty() {
                let body = serde_json::to_vec(&request).told("the body")?;
                return Ok(Clean { body, rules });
            }
            rules.extend(found.secrets.values().cloned());
            TakeOut::new(found, round >= REDACTION.attempts)?.from(&mut request, &mut marks)?;
        }
        Err(Fault::new("a text that never scans clean"))
    }

    fn look(&self, request: &mut Value, marks: &Marks, limit: &ScanControl) -> Result<Found> {
        // The values that are texts stand together behind the names and numbers, so that what a rule sees as one isn't torn
        // apart.
        let (mut texts, mut values, mut length) = (Vec::new(), Vec::new(), 0);
        each_text(request, &mut Vec::new(), &mut |name, text, is_number| {
            if name.is_none() && text.len() > LONGEST_NAME {
                return Err(Fault::new("a field's name that is too long"));
            }
            // At most six signs come with it.
            length += name.map_or(0, str::len) + text.len() + 6;
            if length > LONGEST_SCAN {
                return Err(Fault::new("a request that is too long to scan"));
            }
            let to = if name.is_none() || is_number {
                &mut texts
            } else {
                &mut values
            };
            to.push((name.map(str::to_owned), text.to_owned()));
            Ok(None)
        })?;
        texts.append(&mut values);
        // Each text once, as today, because one that repeats, such as a block's type, can tear a secret apart. And each time
        // that it is there, because it can belong to more than one, such as the line that a key begins with.
        let mut seen = HashSet::new();
        let once: Vec<_> = texts.iter().filter(|text| seen.insert(*text)).collect();
        let mut found = Found::default();
        self.look_at(&once, marks, limit, &mut found)?;
        if once.len() < texts.len() {
            self.look_at(&texts.iter().collect::<Vec<_>>(), marks, limit, &mut found)?;
        }
        Ok(found)
    }

    /// At all in one, because a secret can go on from one value into the next, such as a key whose lines are a list.
    fn look_at(
        &self,
        texts: &[&(Option<String>, String)],
        marks: &Marks,
        limit: &ScanControl,
        found: &mut Found,
    ) -> Result<()> {
        let (mut all, mut begins, mut labels) = (String::new(), Vec::new(), Vec::new());
        for (name, text) in texts {
            begins.push(all.len());
            all += &line(name.as_deref(), text);
            labels.push(name.as_ref().map_or(0, |_| all.len() - text.len()));
            all.push('\n');
        }
        let mut whole = BTreeSet::new();
        for (read, from) in readings(all, ESCAPED) {
            let place = |at: usize| from.as_ref().map_or(at, |from| from[at]);
            let index = |at: usize| begins.partition_point(|begin| *begin <= place(at)) - 1;
            for (at, secret, rule) in self.secrets(&read, limit)? {
                let (first, last) = (index(at.start), index(at.end - 1));
                // The name before a value isn't one: the names are scanned by themselves.
                if marks.have(&read, &at) || place(at.end) <= labels[last] && first == last {
                    continue;
                }
                // A rule can also decode what it found, and then the secret isn't in the text as such.
                if first != last || place(at.start) < labels[last] || read.get(at) != Some(&secret) {
                    whole.extend(first..=last);
                }
                // Another text can hold it as it reads without its escapes. And its last backslash can belong to the
                // quote behind it: `places` sees which.
                for (read, _) in readings(secret, ESCAPED) {
                    if let Some(shorter) = read.strip_suffix('\\').filter(|shorter| !shorter.is_empty()) {
                        found.secrets.insert(shorter.into(), rule.clone());
                    }
                    found.secrets.insert(read, rule.clone());
                }
            }
        }
        let whole = whole.into_iter().map(|index| texts[index]);
        found
            .whole
            .extend(whole.map(|(name, text)| line(name.as_deref(), text)));
        Ok(())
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
        Ok(visible
            .map(|finding| {
                // The line's end around a secret is none of it, and can be one that `look` put there.
                let secret = finding.secret.trim_start_matches('\n');
                let start = finding.location.start_offset + finding.secret.len() - secret.len();
                let secret = secret.trim_end_matches('\n');
                (start..start + secret.len(), secret.to_owned(), finding.rule_id)
            })
            .filter(|(_, secret, rule)| {
                let secret = secret.trim_end_matches('\\');
                !secret.is_empty() && !(rule == GUESS && is_model_name(secret))
            })
            .collect())
    }
}

/// How much a scan of the request takes, in bytes of the text to scan. It reads the request without keeping it.
pub fn weight(body: &[u8]) -> Result<usize> {
    let body = std::str::from_utf8(body).told("the body")?;
    let of = |body: &str| {
        let mut sum = 0;
        let mut from = serde_json::Deserializer::from_str(body);
        Weigh { name: 0, sum: &mut sum }.deserialize(&mut from).map(|()| sum)
    };
    of(body).or_else(|_| of(&without_half_signs(body))).told("the body")
}

struct Weigh<'a> {
    /// How long the name is that stands before each value.
    name: usize,
    sum: &'a mut usize,
}

impl Weigh<'_> {
    fn add<E>(self, text: usize) -> std::result::Result<(), E> {
        *self.sum += self.name + text + EACH;
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for Weigh<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, from: D) -> std::result::Result<(), D::Error> {
        from.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Weigh<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("JSON")
    }

    fn visit_unit<E: Error>(self) -> std::result::Result<(), E> {
        self.add(0)
    }

    fn visit_bool<E: Error>(self, _: bool) -> std::result::Result<(), E> {
        self.add(0)
    }

    fn visit_u64<E: Error>(self, _: u64) -> std::result::Result<(), E> {
        self.add(0)
    }

    fn visit_i64<E: Error>(self, _: i64) -> std::result::Result<(), E> {
        self.add(0)
    }

    fn visit_str<E: Error>(self, text: &str) -> std::result::Result<(), E> {
        self.add(text.len())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> std::result::Result<(), A::Error> {
        *self.sum += EACH;
        let Self { name, sum } = self;
        while list.next_element_seed(Weigh { name, sum: &mut *sum })?.is_some() {}
        Ok(())
    }

    /// A number that isn't a plain integer comes as an object too, with one field.
    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> std::result::Result<(), A::Error> {
        *self.sum += EACH;
        while let Some(name) = fields.next_key::<Cow<str>>()? {
            let name = name.len();
            *self.sum += name + EACH;
            fields.next_value_seed(Weigh {
                name,
                sum: &mut *self.sum,
            })?;
        }
        Ok(())
    }
}

/// The text with the name of its field, as in an assignment: some rules need both. A name stands in quotes too, so that
/// a finding before it doesn't run on into it.
fn line(name: Option<&str>, text: &str) -> Line {
    name.map_or_else(|| format!("\"{text}\""), |name| format!("\"{name}\" = {text}"))
}

struct TakeOut {
    /// All looked for at once.
    secrets: NFA,
    rules: Vec<String>,
    whole: HashSet<Line>,
    /// Whether every text with a secret goes as a whole.
    all_whole: bool,
}

impl TakeOut {
    fn new(found: Found, all_whole: bool) -> Result<Self> {
        let (secrets, rules): (Vec<_>, _) = found.secrets.into_iter().unzip();
        Ok(Self {
            secrets: NFA::new(secrets).told("the secrets")?,
            rules,
            whole: found.whole,
            all_whole,
        })
    }

    fn from(&self, request: &mut Value, marks: &mut Marks) -> Result<()> {
        each_text(request, &mut Vec::new(), &mut |name, text, _| {
            self.redacted(name, text, marks)
        })
    }

    /// The text without the secrets, or none if it has none.
    fn redacted(&self, name: Option<&str>, text: &str, marks: &mut Marks) -> Result<Option<String>> {
        let places = self.places(text)?;
        let one = |(from, to, secret): (usize, usize, usize)| Cut {
            at: from..to,
            mark: REDACTION
                .mark
                .replace("{rule}", &self.rules[secret])
                .replace("{length}", &(to - from).to_string()),
            bare: false,
        };
        let cuts = if self.whole.contains(&line(name, text)) || self.all_whole && !places.is_empty() {
            vec![Cut {
                at: 0..text.len(),
                mark: REDACTION.whole.clone(),
                bare: false,
            }]
        } else if places.is_empty() {
            return Ok(None);
        } else {
            places.into_iter().map(one).collect()
        };
        // An object in a text, as a tool's arguments are, has to stay one, with all its fields.
        Ok(Some(match parts(text) {
            None => without(text, cuts, marks),
            Some(parts) => without(text, self.inside(cuts, text, &parts)?, marks),
        }))
    }

    /// The same cuts, so that the object keeps its form: one that goes over several parts takes from each what is in it. Only
    /// a name that is a plain word and holds no secret stays then, such as `dry_run`, to say what its value is for.
    fn inside(&self, cuts: Vec<Cut>, text: &str, parts: &[(Range<usize>, Part)]) -> Result<Vec<Cut>> {
        let mut out = Vec::new();
        for cut in cuts {
            let first = parts.partition_point(|(at, _)| at.end <= cut.at.start);
            let count = parts[first..]
                .iter()
                .take_while(|(at, _)| at.start < cut.at.end)
                .count();
            for (at, part) in &parts[first..first + count] {
                let word = text[at.clone()]
                    .bytes()
                    .all(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'-');
                if *part == Part::Name && count > 1 && word && self.places(&text[at.clone()])?.is_empty() {
                    continue;
                }
                let bare = *part == Part::Number;
                let both = at.start.max(cut.at.start)..at.end.min(cut.at.end);
                out.push(Cut {
                    at: if bare { at.clone() } else { both },
                    bare,
                    ..cut.clone()
                });
            }
        }
        // Two can touch the same number.
        out.dedup_by(|next, one| next.at == one.at);
        Ok(out)
    }

    /// Where the secrets are, however they are escaped, in order. Two that overlap are one.
    fn places(&self, text: &str) -> Result<Vec<(usize, usize, usize)>> {
        let (mut all, mut signs) = (Vec::new(), None);
        for (read, from) in readings(text.into(), ESCAPED) {
            let at = |place: usize| from.as_ref().map_or(place, |from| from[place]);
            let mut state = self.secrets.start_state(Anchored::No).told("the secrets")?;
            for (last, byte) in read.bytes().enumerate() {
                state = self.secrets.next_state(Anchored::No, state, byte);
                if self.secrets.is_match(state) {
                    let end = last + 1;
                    let before = &read[..end];
                    let backslashes = end - before.trim_end_matches('\\').len();
                    if backslashes % 2 == 1 && read[end..].starts_with('"') {
                        continue;
                    }
                    // Of those that end here, the first is the longest, and the others are in it.
                    let secret = self.secrets.match_pattern(state, 0);
                    all.push((at(end - self.secrets.pattern_len(secret)), at(end), secret.as_usize()));
                }
            }
            signs = signs.or(from);
        }
        // An escape goes as a whole.
        if let Some(signs) = signs {
            for (from, to, _) in &mut all {
                *from = signs[signs.partition_point(|sign| sign <= from) - 1];
                *to = signs[signs.partition_point(|sign| *sign < *to)];
            }
        }
        all.sort_unstable();
        all.dedup_by(|next, one| {
            let overlap = next.0 < one.1;
            if overlap {
                one.1 = one.1.max(next.1);
            }
            overlap
        });
        Ok(all)
    }
}

/// A part of a text that goes, and what comes in its place.
#[derive(Clone)]
struct Cut {
    at: Range<usize>,
    mark: String,
    /// Whether it is a number, which has no quotes for a mark to stand in.
    bare: bool,
}

fn without(text: &str, cuts: Vec<Cut>, marks: &mut Marks) -> String {
    let (mut out, mut last) = (String::new(), 0);
    for Cut { at, mark, bare } in cuts {
        let quote = if bare { "\"" } else { "" };
        let mark = marks.of(&text[at.clone()], &mark);
        out += &format!("{}{quote}{mark}{quote}", &text[last..at.start]);
        last = at.end;
    }
    out + &text[last..]
}

/// What a JSON object consists of, besides signs and words such as `true`.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Name,
    Text,
    Number,
}

/// Where the parts of a JSON object in a text are, without their quotes. None if the text is something else.
fn parts(text: &str) -> Option<Vec<(Range<usize>, Part)>> {
    text.trim_start().starts_with('{').then_some(())?;
    let (bytes, mut at, mut out) = (text.as_bytes(), 0, Vec::new());
    while let Some(byte) = bytes.get(at) {
        let start = at;
        match byte {
            b'"' => {
                at += 1;
                while *bytes.get(at)? != b'"' {
                    at += if bytes[at] == b'\\' { escape(&text[at..])?.1 } else { 1 };
                }
                at += 1;
                let is_name = text[at..].trim_start().starts_with(':');
                out.push((start + 1..at - 1, if is_name { Part::Name } else { Part::Text }));
            }
            b'-' | b'0'..=b'9' => {
                let more = bytes[at..]
                    .iter()
                    .take_while(|b| matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'));
                at += more.count();
                out.push((start..at, Part::Number));
            }
            b'{' | b'}' | b'[' | b']' | b':' | b',' | b' ' | b'\n' | b'\r' | b'\t' => at += 1,
            _ => {
                at += ["true", "false", "null"]
                    .iter()
                    .find(|word| text[at..].starts_with(**word))?
                    .len()
            }
        }
    }
    Some(out)
}

/// How many quotes a JSON text has around its names and values.
fn quotes(text: &str) -> usize {
    let mut escaped = false;
    let around = text.bytes().filter(|byte| {
        let quote = *byte == b'"' && !escaped;
        escaped = *byte == b'\\' && !escaped;
        quote
    });
    around.count()
}

/// Goes to each text, name and number of a request, and puts what `to` returns in its place. A value comes with the name
/// of its field, a name without one. The last argument says whether it is a number.
fn each_text(
    value: &mut Value,
    path: &mut Vec<String>,
    to: &mut impl FnMut(Option<&str>, &str, bool) -> Result<Option<String>>,
) -> Result<()> {
    let text = match value {
        Value::Object(fields) => {
            for (name, mut value) in std::mem::take(fields) {
                let new = to(None, &name, false)?;
                path.push(name);
                each_text(&mut value, path, to)?;
                fields.insert(new.or(path.pop()).unwrap_or_default(), value);
            }
            return Ok(());
        }
        Value::Array(items) => {
            path.push(String::new());
            items.iter_mut().try_for_each(|item| each_text(item, path, to))?;
            path.pop();
            return Ok(());
        }
        Value::String(text) => std::mem::take(text),
        Value::Number(number) => number.to_string(),
        Value::Null | Value::Bool(_) => return Ok(()),
    };
    let name = path.iter().rfind(|name| !name.is_empty());
    match to(Some(name.map_or("", String::as_str)), &text, value.is_number())? {
        Some(_) if must_stay(path) => return Err(Fault::new("a secret in a field that can't be changed")),
        Some(new) => *value = new.into(),
        None if value.is_string() => *value = text.into(),
        None => {}
    }
    Ok(())
}

/// Whether the provider refuses the request once this field changed. An element of a list has no name.
fn must_stay(path: &[String]) -> bool {
    let name = |step: &String| if step.is_empty() { "*".into() } else { step.clone() };
    REDACTION
        .unchanged
        .contains(&path.iter().map(name).collect::<Vec<_>>().join("/"))
}

/// Where each byte of a reading stands in the text as it is written, and where that ends. None if it is that text.
type From = Option<Vec<usize>>;

/// The text as it is written, and as it reads without its escapes, up to so many deep.
fn readings(text: String, deep: usize) -> impl Iterator<Item = (String, From)> {
    std::iter::successors(Some((text, None)), |(text, from)| unescaped(text, from)).take(deep + 1)
}

/// The text as it reads without its escapes, or none if it has none.
fn unescaped(text: &str, from: &From) -> Option<(String, From)> {
    text.contains('\\').then_some(())?;
    let (mut out, mut places, mut at) = (String::new(), Vec::new(), 0);
    let place = |at: usize| from.as_ref().map_or(at, |from| from[at]);
    while let Some(next) = text[at..].chars().next() {
        let (sign, length) = escape(&text[at..]).unwrap_or((next, next.len_utf8()));
        out.push(sign);
        // A sign of several bytes begins and ends as one.
        places.resize(out.len(), place(at));
        at += length;
    }
    places.push(place(at));
    (out != text).then_some((out, Some(places)))
}

/// The sign that JSON's escape at the start of this text stands for, and the escape's length.
fn escape(text: &str) -> Option<(char, usize)> {
    text.starts_with('\\').then_some(())?;
    let sign = match text.as_bytes().get(1)? {
        b'u' => {
            let unit = |at: usize| {
                let digits = text.get(at..at + 6)?.strip_prefix("\\u")?;
                let digits = digits.bytes().all(|b| b.is_ascii_hexdigit()).then_some(digits)?;
                u16::from_str_radix(digits, 16).ok()
            };
            let first = unit(0)?;
            if let Some(sign) = char::from_u32(first.into()) {
                return Some((sign, 6));
            }
            // Rust's texts can't hold half an emoji, which a program leaves that cuts a text.
            let half = Some((char::REPLACEMENT_CHARACTER, 6));
            let both = unit(6).and_then(|second| char::decode_utf16([first, second]).next()?.ok());
            return both.map_or(half, |sign| Some((sign, 12)));
        }
        b'n' => '\n',
        b't' => '\t',
        b'r' => '\r',
        b'b' => '\u{8}',
        b'f' => '\u{c}',
        sign @ (b'"' | b'\\' | b'/') => char::from(*sign),
        _ => return None,
    };
    Some((sign, 2))
}

/// The body with a sign for "unreadable" in the place of half an emoji.
fn without_half_signs(body: &str) -> String {
    let (mut out, mut rest) = (String::new(), body);
    while let Some(at) = rest.find('\\') {
        let (sign, length) = escape(&rest[at..]).unwrap_or(('\\', 1));
        let half = sign == char::REPLACEMENT_CHARACTER;
        out += &rest[..at];
        out += if half { "\\ufffd" } else { &rest[at..at + length] };
        rest = &rest[at + length..];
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
    pub static SCAN: LazyLock<Arc<Scan>> = LazyLock::new(|| {
        Arc::new(Scan::new(
            RulesDatabase::from_rule_collection(crate::rules::all().unwrap()).unwrap(),
        ))
    });

    fn key() -> String {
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
        let mark = out["system"].as_str().unwrap().split(' ').nth(1).unwrap();
        assert!(!rules.is_empty() && mark.starts_with("[proxy-redacted:"));
        assert_eq!(out.to_string(), request.to_string().replace(&key, mark));
    }

    #[test]
    fn a_scan_that_takes_too_long_ends_and_not_the_program() {
        let over = ScanControl::default().with_deadline(Instant::now());
        assert!(SCAN.secrets("text", &over).is_err());
    }

    #[test]
    fn a_request_without_a_secret_keeps_its_fields_and_their_order() {
        let body = r#"{"model":"m","temperature":0.10,"seed":18446744073709551617,"messages":[{"role":"user","content":"a \"b\" é {\"c\": [1, 2]}"}],"a":null}"#;
        assert_eq!(SCAN.clean(body.as_bytes()).unwrap().body, body.as_bytes());
        let request = json!({"input": "failing: api key claude-credit-sonnet-4-6 (stream_broken), key claude-sonnet-5, api_key=gemini-3.5-flash"});
        assert_eq!(sent(&request).unwrap(), (request, BTreeSet::new()));
    }

    #[test]
    fn the_value_goes_and_not_only_what_names_it() {
        for (before, secret) in [
            (concat!("Ib", "Password = "), "madeup-pass-9".to_owned()),
            (concat!("IQoJb3JpZ2lu", "X2Vj"), "Zq7Lx9Vb4N".repeat(12)),
            ("db_password: ", "q7Zp2Lx9Vb4N$winter42".into()),
            ("curl -u ", "a:b7Q".into()),
            // Its rule names the group that is the secret; the first one is only the word "token".
            ("sonar_token = ", "q7zp2lx9vb4nc8rt".repeat(3)[..40].to_owned()),
        ] {
            // Where a rule also takes the name, a bare copy stays.
            let bare = if before.contains("curl") { secret.as_str() } else { "" };
            let (out, _) = sent(&json!({"input": [format!("x {before}{secret} https://y"), bare]})).unwrap();
            assert!(!out.to_string().contains(&secret), "{out}");
        }
        let random = concat!("q7Zp2Lx9Vb4N", "c8Rt1Ky6Wm3Hd5");
        let (out, _) = sent(&json!({"input": [{"arguments": {"api_key": random, "path": "src/main.py"}}]})).unwrap();
        assert!(!out.to_string().contains(random) && out["input"][0]["arguments"]["path"] == "src/main.py");
    }

    #[test]
    fn a_secret_that_is_a_name_or_a_number_goes_and_no_field_is_lost() {
        let other = key().replace("planted", "another");
        let (out, _) = sent(&json!({"input": key()})).unwrap();
        let mark = out["input"].as_str().unwrap();
        let fields = json!({key(): 1, other: 2, mark: 3});
        let escaped = fields.to_string().replace("\"[", "\"\\u005b");
        let (out, _) = sent(&json!({"input": [fields, escaped]})).unwrap();
        let inner: Value = serde_json::from_str(out["input"][1].as_str().unwrap()).unwrap();
        for fields in [&out["input"][0], &inner].map(|fields| fields.as_object().unwrap()) {
            assert!(fields.keys().all(|name| name.starts_with(REDACTION.begin())));
            assert_eq!(fields.values().collect::<Vec<_>>(), [&json!(1), &json!(2), &json!(3)]);
        }
        let mut request = json!({"input": [{"pin": 20_280_137, "n": 3}]});
        let secrets = [("20280137".to_owned(), "r".to_owned())].into();
        let found = Found {
            secrets,
            whole: HashSet::new(),
        };
        TakeOut::new(found, false)
            .unwrap()
            .from(&mut request, &mut Marks::default())
            .unwrap();
        assert_eq!(
            request,
            json!({"input": [{"pin": "[proxy-redacted:r:8chars]", "n": 3}]})
        );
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
            assert!(!sent(&request).unwrap_err().to_string().contains("planted"));
        }
    }

    #[test]
    fn no_part_of_a_secret_stays_where_findings_overlap() {
        let secrets = ["cdefgh", "abcdef", "xyxyxy"].map(|secret| (secret.to_owned(), "r".to_owned()));
        let found = || Found {
            secrets: secrets.clone().into(),
            whole: [line(Some("a"), "b")].into(),
        };
        let out = TakeOut::new(found(), false).unwrap();
        let sent = |text: &str| out.redacted(Some("a"), text, &mut Marks::default()).unwrap();
        assert_eq!(sent("x abcdefgh y").unwrap(), "x [proxy-redacted:r:8chars] y");
        assert_eq!(sent("xyxyxyxy").unwrap(), "[proxy-redacted:r:8chars]");
        assert_eq!((sent("x abc y"), sent("b")), (None, Some(REDACTION.whole.clone())));
        let out = TakeOut::new(found(), true).unwrap();
        assert_eq!(
            out.redacted(None, "x abcdef y", &mut Marks::default())
                .unwrap()
                .unwrap(),
            REDACTION.whole
        );
    }

    #[test]
    fn a_secret_that_is_written_with_escapes_goes_too() {
        let escaped = format!("\\u0073{}", &key()[1..]);
        let answer = concat!(
            r#"{"Name": "/a", "Type": "Secure"#,
            r#"String", "Value": "planted words"}"#
        );
        for text in [
            answer.to_owned(),
            json!({"stdout": answer}).to_string(),
            json!([json!({"stdout": answer}).to_string()]).to_string(),
            format!("got \"{escaped}\""),
            format!("cut off {}", json!(format!("\"{escaped}"))),
        ] {
            let (out, _) = sent(&json!({"input": text, text: 1})).unwrap();
            let out = out.to_string();
            assert!(out.contains("[proxy-redacted:") && !out.contains("planted"), "{out}");
        }
    }

    #[test]
    fn a_known_secret_goes_also_where_it_is_written_in_another_way() {
        let password = "q7Zp2/Lx9&Vb4N$winter42";
        let copies =
            [r"q7Zp2/Lx9\u0026Vb4N$winter42", r"q7Zp2\/Lx9&Vb4N$winter42"].map(|copy| format!("so \"{copy}\""));
        let (out, _) = sent(&json!({"input": [format!("password={password}"), copies]})).unwrap();
        assert!(!out.to_string().contains("winter42"), "{out}");
        assert!(out["input"][1][0].as_str().unwrap().starts_with("so \"["), "{out}");
        // Also where only the escaped one sets off a rule.
        let (escaped, bare) = (
            r#"{"password":"q7Zp2\u0027Lx9&Vb4N$winter42"}"#,
            "it is q7Zp2'Lx9&Vb4N$winter42 now",
        );
        let (out, _) = sent(&json!({"input": [escaped, bare]})).unwrap();
        assert!(!out.to_string().contains("winter42"), "{out}");
        // Also its last sign, unless that belongs to the quote behind it.
        let ends = r"q7Zp2Lx9Vb4N$winter42\";
        let quoted = json!({"password": ends}).to_string();
        let in_text = json!({"command": "export \"password=q7Zp2Lx9Vb4N$winter42\" now"}).to_string();
        let (out, _) = sent(&json!({"input": [format!("password={ends}"), ends, quoted, in_text]})).unwrap();
        let texts: Vec<_> = out["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|text| text.as_str().unwrap())
            .collect();
        assert!(
            texts[0].ends_with(']') && texts[1].ends_with(']') && texts[2].ends_with("]\"}"),
            "{out}"
        );
        assert!(texts[3].ends_with("]\\\" now\"}"), "{out}");
        // Also one that goes on from one value into the next, and a second that begins and ends as it does.
        let block = |part: &str| format!("-----{part} RSA PRIVATE KEY-----");
        let pem = |line: usize| [block("BEGIN"), random(line), random(line + 1), block("END")];
        let (out, _) = sent(&json!({"input": ["before", pem(1), pem(3), "after"]})).unwrap();
        for gone in [block("BEGIN"), random(1), random(2), random(3), random(4), block("END")] {
            assert!(!out.to_string().contains(&gone), "{out}");
        }
        assert_eq!(
            (&out["input"][0], &out["input"][3]),
            (&json!("before"), &json!("after"))
        );
        // Also where a text that repeats stands between its parts, more often than its rule allows.
        let parts = [
            concat!("curl https", "://example.org"),
            " ",
            " ",
            " ",
            " ",
            " ",
            " ",
            concat!("-u alice", ":q7Zpa9"),
        ];
        let (out, _) = sent(&json!({"input": parts})).unwrap();
        assert!(!out.to_string().contains("q7Zpa9"), "{out}");
        // Also one that is found with its quotes and stands elsewhere as a name.
        let secret = concat!("alice", ":q7Zp2Lx9");
        let word = "aZbYcXdWeVfUgThS";
        let run_on = concat!(r#"{"config":"IbLogin"#, r#"Id=bob",""#).to_owned() + word + r#"":1}"#;
        let (out, _) = sent(&json!({"input": [format!("password={word}"), run_on]})).unwrap();
        assert!(
            !out.to_string().contains(word) && out["input"][1].as_str().unwrap().contains("config"),
            "{out}"
        );
        let command = format!("curl -u \"{secret}\" https://example.org");
        let (out, _) = sent(&json!({"input": [command, json!({secret: 1}).to_string()]})).unwrap();
        assert!(!out.to_string().contains(secret), "{out}");
        // Also with other fields between them.
        let block = |text: &str| json!({"type": "text", "text": text, "box": [0, 1, 2, 3, 4, 5, 6, 7]});
        let (command, secret) = ("curl https://example.org", concat!("alice", ":q7Zpa9"));
        let empty = vec![json!({"type": "text", "role": "x"}); 4];
        let (out, _) = sent(&json!({"input": [block(command), empty, block(&format!("-u {secret}"))]})).unwrap();
        assert!(!out.to_string().contains(secret), "{out}");
        // Also one that is in the mark of another.
        let (out, _) =
            sent(&json!({"input": concat!("curl -u us", "er:7chars https://a ; curl -u a", ":b7Qxxx https://b")}))
                .unwrap();
        assert!(!out.to_string().contains("user:7chars"), "{out}");
        // Also where a part of the copy sets off a rule by itself.
        let text = format!("{} and {} end", key(), key().replace('-', r"\u002d"));
        let (out, _) = sent(&json!({"input": text})).unwrap();
        assert!(
            !out.to_string().contains("planted") && out.to_string().contains("] end"),
            "{out}"
        );
        // Also one that is a part of what we put in the place of another.
        let (out, _) = sent(&json!({"input": "password=proxy-redacted now"})).unwrap();
        assert!(out["input"].as_str().unwrap().starts_with("password=[proxy-redacted:"));
    }

    #[test]
    fn a_tools_arguments_stay_an_object() {
        let secrets = [r#"1,"b":"cd""#, "nine"].map(|secret| (secret.to_owned(), "r".to_owned()));
        let found = Found {
            secrets: secrets.into(),
            whole: HashSet::new(),
        };
        let mut out = TakeOut::new(found, false).unwrap();
        let arguments = concat!(
            r#"{"config":"Ib"#,
            r#"Password=hunter2","dry_run":true,"note":"safe mode","emoji":"\ud800"}"#
        );
        let (lost, _) = sent(&json!({"input": [{"content": arguments}]})).unwrap();
        let mark = "[proxy-redacted:custom.nousergon-ibkr-config-credential-line:47chars";
        let kept = format!(r#"{{"config":"{mark}]","dry_run":true,"note":"{mark} 2] mode","emoji":"\ud800"}}"#);
        assert_eq!(lost["input"][0]["content"], kept);
        let (list, _) = sent(&json!({"arguments": [format!("say {}", key())]})).unwrap();
        assert!(list["arguments"][0].as_str().unwrap().starts_with("say ["), "{list}");
        let new = |out: &TakeOut, text: &str| out.redacted(None, text, &mut Marks::default()).unwrap().unwrap();
        let mark = "[proxy-redacted:r:10chars";
        let kept = format!(r#"{{"a":"{mark}]","b":"{mark} 2]","c":null}}"#);
        assert_eq!(new(&out, r#"{"a":-1,"b":"cd","c":null}"#), kept);
        // Its names go too, unless they are plain words that stand with others in a finding.
        assert_eq!(new(&out, r#"{"nine":1}"#), r#"{"[proxy-redacted:r:4chars]":1}"#);
        // An escape goes as a whole.
        assert_eq!(
            new(&out, r#"{"a":"\nine","nine":3}"#),
            r#"{"a":"[proxy-redacted:r:5chars]","[proxy-redacted:r:4chars]":3}"#
        );
        out.all_whole = true;
        let whole = |number: u8| format!("{} {number}]", REDACTION.whole.trim_end_matches(']'));
        let kept = format!(r#"{{"a":"{}","{}":["{}"]}}"#, REDACTION.whole, whole(2), whole(3));
        assert_eq!(new(&out, r#"{"a":"nine","b:7":[3]}"#), kept);
    }

    #[test]
    fn a_field_that_would_be_lost_or_a_scan_without_end_refuses_the_request() {
        for body in [
            format!(r#"{{"input": "{}", "input": "x"}}"#, key()),
            r#"{"\ud800": 1, "\ufffd": 2}"#.into(),
            // What serde_json takes for a number.
            r#"{"input": {"$serde_json::private::Number": "123"}}"#.into(),
            r#"{"input": {"\u0024serde_json::private::Number": "123"}}"#.into(),
            // Each number is scanned with its field's name, which makes 40 MB of this.
            json!({("a".repeat(LONGEST_NAME)): ([0].repeat(40_000))}).to_string(),
        ] {
            assert!(SCAN.clean(body.as_bytes()).is_err(), "{body}");
        }
        assert!(sent(&json!({"\"$serde_json::private::Number\"": "\"a\""})).is_ok());
    }

    #[test]
    fn half_an_emoji_does_not_stop_a_request() {
        let body = r#"{"input":"a \ud83d b \\ud83d \ud83d\ude00"}"#;
        let clean = String::from_utf8(SCAN.clean(body.as_bytes()).unwrap().body).unwrap();
        assert_eq!(clean, r#"{"input":"a � b \\ud83d 😀"}"#);
        assert!(SCAN.clean(br#"{"input":"a\uZZZZb"}"#).is_err());
    }

    #[test]
    fn the_text_around_a_secret_stays_also_where_its_mark_sets_off_a_rule_again() {
        for (before, secret, after) in [
            ("a postgresql://app:", "olNV9ds0HqtO93L7", "@db:5432/orders b"),
            (
                "get http://",
                concat!("cafeb4b3:d3adb3", "3f"),
                "@gems.contribsys.com/ now",
            ),
            ("db_password=", "q7Zp2Lx9Vb4N$winter42", " b"),
        ] {
            let text = json!({"out": format!("{before}{secret}{after}")});
            let (out, _) = sent(&json!({"input": [text, text.to_string()]})).unwrap();
            let inner: Value = serde_json::from_str(out["input"][1].as_str().unwrap()).unwrap();
            for text in [&out["input"][0]["out"], &inner["out"]].map(|text| text.as_str().unwrap()) {
                let cut = text.starts_with(before) && text.ends_with(after);
                assert!(cut && !text.contains(&secret[secret.len() - 8..]), "{text}");
            }
        }
    }
}
