//! The one way through a request, for looking and for taking out, so that nothing is seen by one and not by the other.
//!
//! It goes through the JSON as it is written: a field that is there twice is two fields, and a value that doesn't change
//! stays as it came. JSON inside a text is part of the way, because a secret can be written there with escapes.

use crate::fault::{Fault, Result, Told};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::value::RawValue;
use std::{collections::BTreeSet, fmt};

/// A request nests about ten deep, and each level takes some of the stack.
const DEEPEST: usize = 128;

pub trait Visit {
    fn object(&mut self, _fields: &Fields) {}
    /// A text, a number or the name of a field (then `name` is none), and what should stand there instead.
    fn text(&mut self, name: Option<&str>, text: &str) -> Option<String>;
}

pub struct Fields<'a>(pub Vec<(String, &'a RawValue)>);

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
                while let Some(field) = map.next_entry()? {
                    fields.push(field);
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
            let mut out = Vec::new();
            for item in items {
                path.push(String::new());
                let new = self::json(visit, path, name, item.get())?;
                path.pop();
                changed |= new.is_some();
                out.push(new.unwrap_or_else(|| item.get().into()));
            }
            Ok(changed.then(|| format!("[{}]", out.join(","))))
        }
        Some(b'"') => {
            let old: String = serde_json::from_str(json).told("a text")?;
            let Some(new) = text(visit, path, Some(name), &old)? else {
                return Ok(None);
            };
            if must_stay(path) {
                return Err(Fault::new("a secret in a field that can't be changed"));
            }
            quoted(&new).map(Some)
        }
        Some(b'-' | b'0'..=b'9') => visit.text(Some(name), json).map(|new| quoted(&new)).transpose(),
        _ => Ok(None), // true, false or null
    }
}

fn object(visit: &mut impl Visit, path: &mut Vec<String>, json: &str) -> Result<Option<String>> {
    let fields: Fields = serde_json::from_str(json).told("an object")?;
    visit.object(&fields);
    let mut names: BTreeSet<String> = fields.0.iter().map(|(name, _)| name.clone()).collect();
    let mut changed = false;
    let mut out: Vec<(String, String)> = Vec::new();
    for (name, value) in fields.0 {
        let new = text(visit, path, None, &name)?;
        path.push(name);
        let value_now = self::json(visit, path, &path[path.len() - 1].clone(), value.get())?;
        let name = path.pop().unwrap_or_default();
        changed |= new.is_some() || value_now.is_some();
        // Never the name of another field, or a reader would drop one of the two.
        let name = match new {
            Some(mut new) => {
                while !names.insert(new.clone()) {
                    new.push('+');
                }
                new
            }
            None => name,
        };
        out.push((name, value_now.unwrap_or_else(|| value.get().into())));
    }
    if !changed {
        return Ok(None);
    }
    let fields = out.iter().map(|(name, value)| Ok(format!("{}:{value}", quoted(name)?)));
    Ok(Some(format!("{{{}}}", fields.collect::<Result<Vec<_>>>()?.join(","))))
}

fn text(visit: &mut impl Visit, path: &mut Vec<String>, name: Option<&str>, old: &str) -> Result<Option<String>> {
    let mut new = String::new();
    path.push("a text".into());
    for (part, is_json) in parts(old)? {
        let changed = if is_json {
            json(visit, path, name.unwrap_or(""), part)?
        } else {
            None
        };
        new += changed.as_deref().unwrap_or(part);
    }
    path.pop();
    if let Some(clean) = visit.text(name, &new) {
        new = clean;
    }
    Ok((new != old).then_some(new))
}

/// A text in its parts, and whether each is JSON: an object, a list, or a text in quotes that has an escape.
fn parts(text: &str) -> Result<Vec<(&str, bool)>> {
    let mut read = Reader { text, failed: 0 };
    let (mut out, mut last, mut from) = (Vec::new(), 0, 0);
    // Every quote before this has a backslash and ends where an earlier one did, so it opens nothing.
    let mut quotes_from = 0;
    while let Some(at) = text[from..].find(['{', '[', '"']).map(|at| from + at) {
        from = at + 1;
        let is_quote = text[at..].starts_with('"');
        if is_quote && at < quotes_from {
            continue;
        }
        let end = match read.json(at)? {
            Ok(end) => end,
            Err(failed) => {
                if is_quote {
                    quotes_from = failed;
                }
                continue;
            }
        };
        if is_quote {
            if !text[at..end].contains('\\') {
                continue;
            }
            // It can also be the end of something else. Then an object begins behind it that goes on after its "end".
            if let Some(object) = read.crossing(at, end)? {
                quotes_from = object;
                continue;
            }
        }
        out.extend([(&text[last..at], false), (&text[at..end], true)]);
        (last, from) = (end, end);
    }
    out.push((&text[last..], false));
    Ok(out)
}

struct Reader<'a> {
    text: &'a str,
    /// How many bytes were read for objects and lists that turned out to be none.
    failed: usize,
}

impl Reader<'_> {
    /// Where the JSON ends that begins at `at`, or else where it stops being JSON.
    fn json(&mut self, at: usize) -> Result<std::result::Result<usize, usize>> {
        let rest = &self.text[at..];
        let mut json = serde_json::Deserializer::from_str(rest).into_iter::<&RawValue>();
        let error = match json.next() {
            Some(Ok(json)) => return Ok(Ok(at + json.get().len())),
            Some(Err(error)) => error,
            None => return Ok(Err(at)),
        };
        let lines = rest.split_inclusive('\n').take(error.line() - 1);
        let read = lines.map(str::len).sum::<usize>() + error.column();
        if !rest.starts_with('"') {
            self.failed += read;
        }
        // Each level of a broken nest is read to where it breaks, so this is a nest of more than so many levels.
        if self.failed > DEEPEST * self.text.len() {
            return Err(Fault::new("nested too deep"));
        }
        Ok(Err(at + read))
    }

    /// Where an object or a list begins in this part that ends behind it.
    fn crossing(&mut self, mut from: usize, to: usize) -> Result<Option<usize>> {
        while let Some(at) = self.text[from..to].find(['{', '[']).map(|at| from + at) {
            from = match self.json(at)? {
                Ok(end) if end > to => return Ok(Some(at)),
                Ok(end) => end,
                Err(_) => at + 1,
            };
        }
        Ok(None)
    }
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
