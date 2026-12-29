//! Keeps agentgateway's settings and keys true: reads what they come from every minute and writes what changed.

use crate::{
    config::{Config, SignIn},
    plan,
    serve::log,
    settings,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::Command,
    thread,
    time::{Duration, Instant, SystemTime},
};

const EVERY: Duration = Duration::from_secs(60);
/// AWS is asked for parameters and usage this often.
const REREAD: Duration = Duration::from_secs(300);
/// The proof that is traded once for a token. Anthropic takes none that lives longer.
const PROOF_SECONDS: &str = "900";

pub struct Upkeep {
    config: Config,
    parameters: BTreeMap<String, String>,
    records: BTreeMap<String, plan::Record>,
    read: Option<Instant>,
    renew: BTreeMap<String, Instant>,
    written: String,
}

impl Upkeep {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            parameters: BTreeMap::new(),
            records: BTreeMap::new(),
            read: None,
            renew: BTreeMap::new(),
            written: String::new(),
        }
    }

    /// Never ends. Whatever fails is logged, tried again in a minute, and leaves the settings as they were. The file
    /// `kept` is as old as the last round without a failure.
    pub fn run(mut self) {
        let mut failed = String::new();
        loop {
            let round = self
                .once()
                .and_then(|()| Ok(fs::write(self.config.directory.join("kept"), "")?));
            let error = round.err().map(|e| format!("{e:#}")).unwrap_or_default();
            if error != failed {
                log("upkeep", json!({"failed": error}));
                failed = error;
            }
            thread::sleep(EVERY);
        }
    }

    pub fn once(&mut self) -> Result<()> {
        let mut read = Ok(());
        if self.read.is_none_or(|at| at.elapsed() >= REREAD) {
            read = self.reread();
            if read.is_ok() {
                self.read = Some(Instant::now());
            }
        }
        // While AWS is away the last answers serve, and time still closes a plan.
        let written = self.write_all();
        read.and(written)
    }

    fn write_all(&mut self) -> Result<()> {
        let signed_in = self.sign_in();
        for (host, provider) in &self.config.providers {
            if let Some(key) = &provider.key {
                write(
                    Path::new(&settings::key_file(&self.config.directory, host)),
                    self.parameter(key)?,
                )?;
            }
        }
        let list = settings::models(&fs::read_to_string(&self.config.models)?).context("model list")?;
        // A line or record that can't be read closes the plan and stops nothing else.
        let line = self
            .config
            .usage_line
            .as_ref()
            .and_then(|at| plan::Line::read(&fs::read_to_string(&at.file).ok()?, &at.table).ok());
        let plans = self
            .config
            .plans
            .iter()
            .filter(|(_, p)| p.usage.is_some())
            .map(|(name, _)| {
                (
                    name.clone(),
                    plan::standing(self.records.get(name), line, SystemTime::now()),
                )
            })
            .collect();
        let tokens = self
            .config
            .callers
            .iter()
            .map(|(name, caller)| Ok((name.clone(), self.parameter(&caller.token)?.to_owned())))
            .collect::<Result<_>>()?;
        let database = self
            .config
            .database
            .as_ref()
            .map(|name| self.parameter(name))
            .transpose()?;
        let settings =
            serde_json::to_string_pretty(&settings::render(&self.config, &list, database, &tokens, &plans)?)?;
        if settings != self.written {
            write(&self.config.directory.join("settings.json"), &settings)?;
            log("settings", json!({"plans": plans}));
            self.written = settings;
        }
        signed_in
    }

    fn parameter(&self, name: &str) -> Result<&str> {
        self.parameters
            .get(name)
            .map(String::as_str)
            .with_context(|| format!("no parameter {name}"))
    }

    fn reread(&mut self) -> Result<()> {
        let config = &self.config;
        let names: Vec<&String> = config
            .callers
            .values()
            .map(|c| &c.token)
            .chain(config.database.as_ref())
            .chain(
                config
                    .providers
                    .values()
                    .flat_map(|p| p.key.as_ref().or(p.sign_in.as_ref().map(|s| &s.ids))),
            )
            .collect();
        for names in names.chunks(10) {
            let mut ask = vec!["ssm", "get-parameters", "--with-decryption", "--names"];
            ask.extend(names.iter().map(|n| n.as_str()));
            for parameter in aws(&ask)?["Parameters"].as_array().into_iter().flatten() {
                if let (Some(name), Some(value)) = (parameter["Name"].as_str(), parameter["Value"].as_str()) {
                    self.parameters.insert(name.into(), value.trim().into());
                }
            }
        }
        for (name, plan) in &self.config.plans {
            let Some(address) = &plan.usage else { continue };
            match aws(&["s3", "cp", "--quiet", address, "-"]).and_then(|record| Ok(serde_json::from_value(record)?)) {
                Ok(record) => _ = self.records.insert(name.clone(), record),
                Err(error) => log("plan_usage", json!({"plan": name, "failed": format!("{error:#}")})), // the last one is used until it is stale
            }
        }
        Ok(())
    }

    /// A new token for each provider without a key, once half of the old one's time is over.
    fn sign_in(&mut self) -> Result<()> {
        for (host, provider) in &self.config.providers {
            let Some(with) = &provider.sign_in else { continue };
            if self.renew.get(host).is_some_and(|at| Instant::now() < *at) {
                continue;
            }
            let ids = self.parameters.get(&with.ids).context("no ids for the sign-in")?;
            let (token, seconds) = signed_in(with, ids).with_context(|| format!("sign-in at {host}"))?;
            write(Path::new(&settings::key_file(&self.config.directory, host)), &token)?;
            self.renew
                .insert(host.clone(), Instant::now() + Duration::from_secs(seconds / 2));
            log("signed_in", json!({"provider": host, "seconds": seconds}));
        }
        Ok(())
    }
}

/// Trades a proof of this host's role for a token. A proof can be traded only once, so each time has its own.
fn signed_in(with: &SignIn, ids: &str) -> Result<(String, u64)> {
    let mut ask: Value = serde_json::from_str(ids)?;
    let proof = aws(&[
        "sts",
        "get-web-identity-token",
        "--audience",
        &with.audience,
        "--signing-algorithm",
        "RS256",
        "--duration-seconds",
        PROOF_SECONDS,
    ])?;
    ask["grant_type"] = "urn:ietf:params:oauth:grant-type:jwt-bearer".into();
    ask["assertion"] = proof["WebIdentityToken"].as_str().context("AWS gave no proof")?.into();
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build(),
    );
    let answer: Value = agent.post(&with.address).send_json(&ask)?.body_mut().read_json()?;
    let token = answer["access_token"].as_str().context("no token in the answer")?;
    let seconds = answer["expires_in"].as_u64().context("no time in the answer")?;
    ensure!(seconds >= 120, "a token for {seconds} s");
    Ok((token.into(), seconds))
}

/// What the AWS command answers. Its error text names a parameter or an action, and never a value.
fn aws(arguments: &[&str]) -> Result<Value> {
    let done = Command::new("aws")
        .args([
            "--output",
            "json",
            "--cli-connect-timeout",
            "5",
            "--cli-read-timeout",
            "20",
        ])
        .args(arguments)
        .output()?;
    ensure!(
        done.status.success(),
        "aws {} {}: {}",
        arguments[0],
        arguments[1],
        String::from_utf8_lossy(&done.stderr).trim()
    );
    Ok(serde_json::from_slice(&done.stdout)?)
}

/// Readers see the old file or the new one, and never a part.
fn write(path: &Path, text: &str) -> Result<()> {
    if fs::read_to_string(path).is_ok_and(|now| now == text) {
        return Ok(());
    }
    let mut file = tempfile::NamedTempFile::new_in(path.parent().context("no directory")?)?; // only its owner may read it
    file.write_all(text.as_bytes())?;
    file.as_file().set_permissions(fs::Permissions::from_mode(0o600))?;
    file.persist(path)?;
    Ok(())
}
