//! The one way through a request, for looking and for taking out, so that nothing is seen by one and not by the other.
//!
//! It goes through the JSON as it is written: a field that is there twice is two fields, and what doesn't change stays as it
//! came. JSON inside a text is part of the way, because a secret can be written there with escapes.

use crate::fault::{Fault, Result, Told};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::value::RawValue;
use std::fmt;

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
    let mut changed = false;
    let mut out: Vec<(String, String)> = Vec::new();
    for (name, value) in fields.0 {
        let new = text(visit, path, None, &name)?;
        path.push(name);
        let value_now = self::json(visit, path, &path[path.len() - 1].clone(), value.get())?;
        let name = path.pop().unwrap_or_default();
        changed |= new.is_some() || value_now.is_some();
        // Fields that would get the same name each keep one of their own.
        let name = match new {
            Some(mut new) => {
                while out.iter().any(|(other, _)| *other == new) {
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
    let mut out = Vec::new();
    for (part, is_json) in split(text, &['{', '['], DEEPEST, |_| true)? {
        if is_json {
            out.push((part, true));
        } else {
            // Where one quote never closes, all that follow have a backslash and open nothing.
            out.extend(split(part, &['"'], 0, |json| json.contains('\\'))?);
        }
    }
    Ok(out)
}

/// `open`: so many may begin and never close. Each costs a look at all that follows.
fn split<'a>(text: &'a str, starts: &[char], open: usize, wanted: fn(&str) -> bool) -> Result<Vec<(&'a str, bool)>> {
    let (mut out, mut rest, mut from, mut opened) = (Vec::new(), text, 0, 0);
    while let Some(at) = rest[from..].find(starts).map(|at| from + at) {
        let read = serde_json::Deserializer::from_str(&rest[at..])
            .into_iter::<&RawValue>()
            .next();
        from = at + 1;
        match read {
            Some(Ok(json)) if wanted(json.get()) => {
                let end = at + json.get().len();
                out.extend([(&rest[..at], false), (&rest[at..end], true)]);
                (rest, from) = (&rest[end..], 0);
            }
            Some(Err(error)) if error.is_eof() => {
                opened += 1;
                if opened > open {
                    if open == 0 {
                        break;
                    }
                    return Err(Fault::new("nested too deep"));
                }
            }
            _ => {}
        }
    }
    out.push((rest, false));
    Ok(out)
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
