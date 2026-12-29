//! The one way through a request, for looking and for taking out, so that nothing is seen by one and not by the other.
//!
//! It goes through the JSON as it is written: a field that is there twice is two fields, and a value that doesn't change
//! stays as it came. An object or a list inside a text is part of the way, and so is each text as it reads without its
//! escapes, because a secret can be written with them.

use crate::fault::{Fault, Result, Told};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::value::RawValue;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

/// A request nests about ten deep, and each level takes some of the stack.
const DEEPEST: usize = 128;

/// Escapes inside escapes double the work each time. A text with more goes as a whole.
const MOST_ESCAPED: usize = 8;

pub trait Visit {
    /// Whether it depends on the reader what the object says. Then it goes as a whole.
    fn object(&mut self, fields: &Fields) -> Result<bool>;
    /// A text, a number or the name of a field (then `name` is none), and what has to go from it.
    fn text(&mut self, name: Option<&str>, text: &str) -> Result<Vec<Cut>>;
    /// Whether a text goes as a whole as soon as anything in it has to go.
    fn whole(&self) -> bool {
        false
    }
    /// What stands in the place of this many bytes.
    fn mark(&mut self, _rule: &str, _bytes: usize) -> String {
        String::new()
    }
    /// How a text with marks reads in the end.
    fn shown(&self, text: &str) -> String {
        text.into()
    }
}

/// From where to where in a text, and the rule that wants it.
pub type Cut = (usize, usize, String);
/// The rule of a cut that takes a text as a whole.
pub const ALL_OF_IT: &str = "";
/// The same, where the object that wants it may also be there without escapes, and is then changed in its place.
const UNLESS_INSIDE: &str = " ";

pub struct Fields<'a>(pub Vec<Field<'a>>);

pub struct Field<'a> {
    pub name: String,
    written: &'a str,
    pub value: &'a RawValue,
}

impl<'de> Deserialize<'de> for Fields<'de> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> std::result::Result<Self, D::Error> {
        struct All;
        impl<'de> Visitor<'de> for All {
            type Value = Fields<'de>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
                let mut fields = Vec::new();
                while let Some((name, value)) = map.next_entry::<&RawValue, _>()? {
                    fields.push(Field {
                        name: read(name.get()),
                        written: name.get(),
                        value,
                    });
                }
                Ok(Fields(fields))
            }
        }
        from.deserialize_map(All)
    }
}

/// The JSON with what changed, or none if nothing did.
pub fn json(visit: &mut impl Visit, path: &mut Vec<String>, name: &str, json: &str) -> Result<Option<String>> {
    if path.len() > DEEPEST {
        return Err(Fault::new("nested too deep"));
    }
    match json.as_bytes().first() {
        Some(b'{') => object(visit, path, json),
        Some(b'[') => {
            let items: Vec<&RawValue> = serde_json::from_str(json).told("a list")?;
            let mut changed = false;
            let mut out: Vec<Option<String>> = Vec::new();
            for item in &items {
                path.push(String::new());
                let new = self::json(visit, path, name, item.get())?;
                path.pop();
                changed |= new.is_some();
                out.push(new);
            }
            let now = out
                .iter()
                .zip(items)
                .map(|(new, old)| new.as_deref().unwrap_or(old.get()));
            Ok(changed.then(|| format!("[{}]", now.collect::<Vec<_>>().join(","))))
        }
        Some(b'"') => {
            let old = read(json);
            let Some(new) = text(visit, path, Some(name), &old)? else {
                return Ok(None);
            };
            if must_stay(path) {
                return Err(Fault::new("a secret in a field that can't be changed"));
            }
            quoted(&new).map(Some)
        }
        Some(b'-' | b'0'..=b'9') => {
            let cuts = visit.text(Some(name), json)?;
            cut(visit, json, cuts).map(|new| quoted(&new)).transpose()
        }
        _ => Ok(None), // true, false or null
    }
}

fn object(visit: &mut impl Visit, path: &mut Vec<String>, json: &str) -> Result<Option<String>> {
    let fields: Fields = serde_json::from_str(json).told("an object")?;
    let ambiguous = visit.object(&fields)?;
    let mut names: BTreeSet<String> = fields.0.iter().map(|field| visit.shown(&field.name)).collect();
    // How many of each new name there are already.
    let mut numbers: BTreeMap<String, usize> = BTreeMap::new();
    let mut changed = false;
    let mut out = Vec::new();
    for Field { name, written, value } in fields.0 {
        let new = text(visit, path, None, &name)?;
        path.push(name.clone());
        let value_now = self::json(visit, path, &name, value.get())?;
        path.pop();
        changed |= new.is_some() || value_now.is_some();
        // Never the name of another field, or a reader would drop one of the two.
        let name = match new {
            Some(new) => {
                let same = numbers.entry(visit.shown(&new)).or_insert(0);
                let mut free = new.clone();
                while !names.insert(visit.shown(&free)) {
                    *same += 1;
                    free = format!("{new}+{same}");
                }
                quoted(&free)?
            }
            None => written.into(),
        };
        out.push(format!("{name}:{}", value_now.as_deref().unwrap_or(value.get())));
    }
    if ambiguous {
        return quoted(&visit.mark(ALL_OF_IT, json.len())).map(Some);
    }
    Ok(changed.then(|| format!("{{{}}}", out.join(","))))
}

fn text(visit: &mut impl Visit, path: &mut Vec<String>, name: Option<&str>, old: &str) -> Result<Option<String>> {
    path.push("a text".into());
    let before = cuts(visit, path, name, old, 0)?;
    // Without a part of it, a secret that an object is in would not be found any more. So it goes first.
    let within = if crosses(&before, &objects(old)?) {
        None
    } else {
        inside(visit, path, name, old)?
    };
    let new = if visit.whole() && (within.is_some() || !before.is_empty()) {
        cut(visit, old, vec![(0, old.len(), ALL_OF_IT.into())])
    } else if let Some(now) = within {
        let cuts = cuts(visit, path, name, &now, 0)?;
        cut(visit, &now, cuts).or(Some(now))
    } else {
        cut(visit, old, before)
    };
    path.pop();
    Ok(new)
}

/// Whether one of the cuts takes more than a part of an object.
fn crosses(cuts: &[Cut], objects: &[(usize, usize)]) -> bool {
    let known = cuts.iter().filter(|(.., rule)| rule != UNLESS_INSIDE);
    let mut first = known.map(|cut| (cut, objects.get(objects.partition_point(|(_, end)| *end <= cut.0))));
    first.any(|((from, to, _), object)| object.is_some_and(|(start, end)| start < to && (from <= start || end <= to)))
}

/// The text with what changed in its objects and lists.
fn inside(visit: &mut impl Visit, path: &mut Vec<String>, name: Option<&str>, text: &str) -> Result<Option<String>> {
    let (mut out, mut last) = (String::new(), 0);
    for (start, end) in objects(text)? {
        if let Some(new) = json(visit, path, name.unwrap_or(""), &text[start..end])? {
            out += &text[last..start];
            out += &new;
            last = end;
        }
    }
    Ok((last > 0).then(|| out + &text[last..]))
}

/// What has to go from the text, as it is written and as it reads without its escapes.
fn cuts(
    visit: &mut impl Visit,
    path: &mut Vec<String>,
    name: Option<&str>,
    text: &str,
    escaped: usize,
) -> Result<Vec<Cut>> {
    let mut all = visit.text(name, text)?;
    let Some(read) = Unescaped::new(text) else {
        return Ok(all);
    };
    if escaped == MOST_ESCAPED {
        return Ok(vec![(0, text.len(), ALL_OF_IT.into())]);
    }
    let mut more = cuts(visit, path, name, &read.text, escaped + 1)?;
    // An object in here can't be written back in its place. What only its field's name tells takes the text as a whole.
    if more.is_empty() && inside(visit, path, name, &read.text)?.is_some() {
        more.push((0, read.text.len(), UNLESS_INSIDE.into()));
    }
    all.extend(
        more.into_iter()
            .map(|(from, to, rule)| (read.at(from), read.at(to), rule)),
    );
    Ok(all)
}

/// The text without its cuts, or none if there are none. Those that overlap are one.
fn cut(visit: &mut impl Visit, text: &str, mut cuts: Vec<Cut>) -> Option<String> {
    if cuts.is_empty() {
        return None;
    }
    cuts.sort_unstable();
    cuts.dedup_by(|next, kept| {
        let joins = next.0 < kept.1;
        if joins {
            kept.1 = kept.1.max(next.1);
        }
        joins
    });
    let (mut out, mut last) = (String::new(), 0);
    for (from, to, rule) in cuts {
        out += &text[last..from];
        out += &visit.mark(rule.trim(), to - from);
        last = to;
    }
    Some(out + &text[last..])
}

/// A text as it reads without its escapes, and where each part of it was.
struct Unescaped {
    text: String,
    /// Behind each escape: the place in here, and in the text as it is written.
    places: Vec<(usize, usize)>,
}

impl Unescaped {
    /// None if there is no escape in it.
    fn new(written: &str) -> Option<Self> {
        let (mut text, mut places, mut last) = (String::new(), Vec::new(), 0);
        while let Some(at) = written[last..].find('\\').map(|at| last + at) {
            text += &written[last..at];
            let (sign, end) = match escape(&written[at..]) {
                Some((sign, length)) => (sign, at + length),
                None => ('\\', at + 1),
            };
            text.push(sign);
            places.push((text.len(), end));
            last = end;
        }
        text += &written[last..];
        (text != written).then_some(Self { text, places })
    }

    fn at(&self, place: usize) -> usize {
        let before = self.places.partition_point(|(here, _)| *here <= place);
        let (here, there) = before.checked_sub(1).map_or((0, 0), |last| self.places[last]);
        there + place - here
    }
}

/// The sign that JSON's escape at the start of this text stands for, and the escape's length.
fn escape(text: &str) -> Option<(char, usize)> {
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
            let both = char::decode_utf16([first, unit(6)?]).next()?;
            return Some((both.ok()?, 12));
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

/// Where the objects and lists of a text begin and end.
fn objects(text: &str) -> Result<Vec<(usize, usize)>> {
    let (mut out, mut from, mut failed) = (Vec::new(), 0, 0);
    while let Some(at) = text[from..].find(['{', '[']).map(|at| from + at) {
        let rest = &text[at..];
        let mut json = serde_json::Deserializer::from_str(rest).into_iter::<&RawValue>();
        from = match json.next() {
            Some(Ok(json)) => {
                let end = at + json.get().len();
                out.push((at, end));
                end
            }
            Some(Err(error)) => {
                let lines = rest.split_inclusive('\n').take(error.line() - 1);
                failed += lines.map(str::len).sum::<usize>() + error.column();
                at + 1
            }
            None => at + 1,
        };
        // Each level of a broken nest is read to where it breaks, so this is a nest of more than so many levels.
        if failed > DEEPEST * text.len() {
            return Err(Fault::new("nested too deep"));
        }
    }
    Ok(out)
}

/// What a text in JSON says. Half a sign, as where a program cut an emoji in two, stays as it is written.
pub fn read(json: &str) -> String {
    let inside = json.strip_prefix('"').and_then(|text| text.strip_suffix('"'));
    let inside = inside.unwrap_or(json);
    Unescaped::new(inside).map_or_else(|| inside.into(), |read| read.text)
}

fn quoted(text: &str) -> Result<String> {
    serde_json::to_string(text).told("a text")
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
