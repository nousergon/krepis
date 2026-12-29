//! What an operator says about one router. No secret is in it, only where each is kept.

use serde::Deserialize;
use std::{collections::BTreeMap, net::SocketAddr, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Where agentgateway asks for the scan of a request.
    pub scan: SocketAddr,
    /// The model list. A path in this file that isn't absolute starts at this file's directory.
    pub models: PathBuf,
    /// For settings.json, which agentgateway reads again when it changes, and the keys that it names. Nobody else may read it.
    pub directory: PathBuf,
    /// The parameter with the address of the database for agentgateway's records of each call.
    pub database: Option<String>,
    /// Settings of agentgateway that are passed on as they are.
    pub agentgateway: toml::Table,
    pub callers: BTreeMap<String, Caller>,
    /// By the host that the model list gives each model.
    pub providers: BTreeMap<String, Provider>,
    #[serde(default)]
    pub plans: BTreeMap<String, Plan>,
    pub usage_line: Option<LineFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Caller {
    /// The parameter with its token. It is presented as `sk-` and the token.
    pub token: String,
    /// The plans that this caller may use, with a sign-in of its own.
    #[serde(default)]
    pub plans: Vec<String>,
    /// The models that it may use, beside those of its plans; all if left out.
    pub models: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    pub address: String,
    pub kind: Kind,
    /// The parameter with its key. With `sign_in` there is none.
    pub key: Option<String>,
    pub sign_in: Option<SignIn>,
}

impl Provider {
    /// The parameter that it can't be used without.
    pub fn parameter(&self) -> Option<&String> {
        self.key.as_ref().or(self.sign_in.as_ref().map(|with| &with.ids))
    }
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Anthropic,
    Openai,
    Deepinfra,
}

/// Anthropic's sign-in with a proof that AWS gives of this host's role, instead of a key.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignIn {
    pub address: String,
    pub audience: String,
    /// The parameter with the ids that the exchange needs, as JSON.
    pub ids: String,
}

/// A subscription: its maker's own program brings the sign-in, and the router passes it on and keeps none of it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub address: String,
    pub kind: Kind,
    /// The keywords of the model list that the plan has.
    pub keywords: Vec<String>,
    /// How that program's user-agent begins.
    pub program: String,
    /// How the sign-in begins, which tells it from a key.
    pub sign_in: String,
    /// The s3:// address of what the plan's meter wrote last.
    pub usage: Option<String>,
}

/// The file and table that hold the usage line: `percent` and `hours`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineFile {
    pub file: PathBuf,
    pub table: String,
}
