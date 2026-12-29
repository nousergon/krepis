//! What may be said about a failure: our own words, and the kind and place of an error. Never its text, which can quote a
//! secret or a request. No other error turns into a `Fault` by itself, so `?` can't let one through.

use std::{any::type_name, error::Error, fmt};

pub struct Fault(String);

pub type Result<T> = std::result::Result<T, Fault>;

impl Fault {
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The program's last words, when `main` fails.
impl fmt::Debug for Fault {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub trait Told<T> {
    /// A failure at `what`, in words of ours.
    fn told(self, what: &str) -> Result<T>;
}

impl<T> Told<T> for Option<T> {
    fn told(self, what: &str) -> Result<T> {
        self.ok_or_else(|| Fault::new(what))
    }
}

impl<T, E: Error + 'static> Told<T> for std::result::Result<T, E> {
    fn told(self, what: &str) -> Result<T> {
        self.map_err(|error| Fault(format!("{what}: {}", kind(&error))))
    }
}

fn kind<E: Error + 'static>(error: &E) -> String {
    let any: &(dyn Error + 'static) = error;
    if let Some(e) = any.downcast_ref::<std::io::Error>() {
        format!("{:?}", e.kind())
    } else if let Some(e) = any.downcast_ref::<serde_json::Error>() {
        format!("JSON, line {} column {}", e.line(), e.column())
    } else if let Some(e) = any.downcast_ref::<serde_yaml_ng::Error>() {
        format!("YAML, line {}", e.location().map_or(0, |at| at.line()))
    } else if let Some(e) = any.downcast_ref::<toml::de::Error>() {
        format!("TOML, byte {}", e.span().map_or(0, |at| at.start))
    } else if let Some(e) = any.downcast_ref::<ureq::Error>() {
        match e {
            ureq::Error::StatusCode(status) => format!("HTTP {status}"),
            ureq::Error::Io(e) => kind(e),
            ureq::Error::Json(e) => kind(e),
            ureq::Error::Timeout(_) => "too slow".into(),
            _ => "no connection".into(),
        }
    } else {
        type_name::<E>().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_that_quotes_a_secret_is_told_without_it() {
        let json = serde_json::from_str::<bool>("\n\"planted\"")
            .told("the ids")
            .unwrap_err();
        assert_eq!(json.to_string(), "the ids: JSON, line 2 column 9");
        let toml = "key = planted".parse::<toml::Table>().told("the settings").unwrap_err();
        assert_eq!(format!("{toml:?}"), "the settings: TOML, byte 6");
        let other = Err::<(), _>(std::io::Error::other("planted"))
            .told("a file")
            .unwrap_err();
        assert_eq!(other.to_string(), "a file: Other");
    }
}
