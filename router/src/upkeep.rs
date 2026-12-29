//! Keeps agentgateway's settings and keys true. Every minute it writes what has changed; AWS is asked every five.

use crate::{
    config::{Config, Provider, SignIn},
    fault::{Fault, Result, Told},
    plan,
    serve::log,
    settings,
};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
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
    aws: Aws,
    /// What AWS had at the last whole read. None before the first: then nothing is written, and what an earlier run
    /// left goes on serving.
    parameters: Option<BTreeMap<String, String>>,
    records: BTreeMap<String, plan::Record>,
    read: Option<Instant>,
    /// By provider: the token, and when to get the next one.
    tokens: BTreeMap<String, (String, Instant)>,
}

impl Upkeep {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            aws: Aws("aws".into()),
            parameters: None,
            records: BTreeMap::new(),
            read: None,
            tokens: BTreeMap::new(),
        }
    }

    /// Never ends. What fails is logged and tried again in a minute. The file `kept` is as old as the last round in
    /// which nothing failed.
    pub fn run(mut self) {
        let mut before = Vec::new();
        loop {
            let mut failed = self.once();
            if failed.is_empty() {
                failed.extend(fs::write(self.config.directory.join("kept"), "").told("kept").err());
            }
            let failed: Vec<_> = failed.iter().map(Fault::to_string).collect();
            if failed != before {
                log("upkeep", json!({"failed": failed}));
                before = failed;
            }
            thread::sleep(EVERY);
        }
    }

    /// One round, and everything in it that failed. A failure keeps nothing else from being done.
    fn once(&mut self) -> Vec<Fault> {
        let mut failed = Vec::new();
        if self.read.is_none_or(|at| at.elapsed() >= REREAD) {
            self.reread(&mut failed);
            self.read = failed.is_empty().then(Instant::now);
        }
        // While AWS is away the last answers serve, and time still closes a plan.
        let Some(parameters) = self.parameters.clone() else {
            return failed;
        };
        self.sign_in(&parameters, &mut failed);
        if let Err(fault) = self.write_all(&parameters, &mut failed) {
            failed.push(fault);
        }
        let missing = self.names().into_iter().filter(|name| !parameters.contains_key(*name));
        failed.extend(missing.map(|name| Fault::new(format!("no parameter {name}"))));
        failed
    }

    fn names(&self) -> BTreeSet<&String> {
        let callers = self.config.callers.values().map(|caller| &caller.token);
        let providers = self.config.providers.values().filter_map(Provider::parameter);
        callers.chain(&self.config.database).chain(providers).collect()
    }

    fn reread(&mut self, failed: &mut Vec<Fault>) {
        match self.aws.parameters(&self.names()) {
            Ok(now) => self.parameters = Some(now),
            Err(fault) => failed.push(fault),
        }
        for (name, plan) in &self.config.plans {
            let Some(address) = &plan.usage else { continue };
            let record = self
                .aws
                .ask(&["s3", "cp", "--quiet", address, "-"])
                .and_then(|record| serde_json::from_value::<plan::Record>(record).told("the record"));
            match record {
                Ok(record) => {
                    // Its meter has an alarm of its own, so this is said and doesn't count as a failure here.
                    if let Some(why) = plan::unusable(&record, SystemTime::now()) {
                        log("plan_usage", json!({"plan": name, "unusable": why}));
                    }
                    self.records.insert(name.clone(), record);
                }
                Err(fault) => {
                    self.records.remove(name); // no new work starts on what may have changed
                    failed.push(Fault::new(format!("the use of {name}: {fault}")));
                }
            }
        }
    }

    /// A new token for each provider without a key, once half of the old one's time is over.
    fn sign_in(&mut self, parameters: &BTreeMap<String, String>, failed: &mut Vec<Fault>) {
        for (host, provider) in &self.config.providers {
            let Some(with) = &provider.sign_in else { continue };
            let Some(ids) = parameters.get(&with.ids) else {
                self.tokens.remove(host);
                continue;
            };
            if self.tokens.get(host).is_some_and(|(_, renew)| Instant::now() < *renew) {
                continue;
            }
            match signed_in(&self.aws, with, ids) {
                Ok((token, seconds)) => {
                    let renew = Instant::now() + Duration::from_secs(seconds / 2);
                    self.tokens.insert(host.clone(), (token, renew));
                    log("signed_in", json!({"provider": host, "seconds": seconds}));
                }
                Err(fault) => failed.push(Fault::new(format!("sign-in at {host}: {fault}"))),
            }
        }
    }

    fn write_all(&self, parameters: &BTreeMap<String, String>, failed: &mut Vec<Fault>) -> Result<()> {
        let config = &self.config;
        let (mut usable, mut unusable) = (BTreeSet::new(), Vec::new());
        for (host, provider) in &config.providers {
            let file = PathBuf::from(settings::key_file(&config.directory, host));
            let Some(value) = provider.parameter().and_then(|name| parameters.get(name)) else {
                unusable.push(file);
                continue;
            };
            let key = match provider.sign_in {
                Some(_) => self.tokens.get(host).map(|(token, _)| token),
                None => Some(value),
            };
            if let Some(key) = key {
                write(&file, key)?;
            }
            // Before the first sign-in, the token of an earlier run may still serve.
            if file.exists() {
                usable.insert(host.clone());
            }
        }
        let list = settings::models(&fs::read_to_string(&config.models).told("the model list")?)?;
        // Without its line a plan is closed, and nothing else stops.
        let line = config.usage_line.as_ref().and_then(|at| {
            let text = fs::read_to_string(&at.file).told("the usage line's file");
            text.and_then(|text| plan::Line::read(&text, &at.table))
                .map_err(|fault| failed.push(fault))
                .ok()
        });
        let with_usage = config.plans.iter().filter(|(_, plan)| plan.usage.is_some());
        let plans = with_usage
            .map(|(name, _)| {
                let standing = plan::standing(self.records.get(name), line, SystemTime::now());
                (name.clone(), standing)
            })
            .collect();
        let tokens = config
            .callers
            .iter()
            .filter_map(|(name, caller)| Some((name.clone(), parameters.get(&caller.token)?.clone())))
            .collect();
        let database = config.database.as_ref().and_then(|name| parameters.get(name));
        let settings = settings::render(config, &list, database.map(String::as_str), &tokens, &usable, &plans)?;
        let settings = serde_json::to_string_pretty(&settings).told("the settings")?;
        if write(&config.directory.join("settings.json"), &settings)? {
            log("settings", json!({"plans": plans}));
        }
        // Only now, when the settings name them no more.
        for file in unusable {
            if file.exists() {
                fs::remove_file(file).told("a key that is gone")?;
            }
        }
        Ok(())
    }
}

/// Trades a proof of this host's role for a token. A proof can be traded only once, so each time has its own.
fn signed_in(aws: &Aws, with: &SignIn, ids: &str) -> Result<(String, u64)> {
    let mut ask: Map<String, Value> = serde_json::from_str(ids).told("its ids")?;
    let proof = aws.ask(&[
        "sts",
        "get-web-identity-token",
        "--audience",
        &with.audience,
        "--signing-algorithm",
        "RS256",
        "--duration-seconds",
        PROOF_SECONDS,
    ])?;
    let proof = proof["WebIdentityToken"].as_str().told("AWS gave no proof")?;
    ask.insert(
        "grant_type".into(),
        "urn:ietf:params:oauth:grant-type:jwt-bearer".into(),
    );
    ask.insert("assertion".into(), proof.into());
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build(),
    );
    let mut answer = agent.post(&with.address).send_json(&ask).told("the exchange")?;
    let answer: Value = answer.body_mut().read_json().told("the answer")?;
    let token = answer["access_token"].as_str().filter(|token| !token.is_empty());
    let seconds = answer["expires_in"].as_u64().filter(|seconds| *seconds >= 120);
    let (token, seconds) = token.zip(seconds).told("no token that lasts in the answer")?;
    Ok((token.into(), seconds))
}

/// The AWS command.
struct Aws(PathBuf);

impl Aws {
    /// Those that exist. AWS names the others apart, and that is no error there.
    fn parameters(&self, names: &BTreeSet<&String>) -> Result<BTreeMap<String, String>> {
        let names: Vec<_> = names.iter().map(|name| name.as_str()).collect();
        let mut found = BTreeMap::new();
        for names in names.chunks(10) {
            let answer = self.ask(&[&["ssm", "get-parameters", "--with-decryption", "--names"], names].concat())?;
            for parameter in answer["Parameters"].as_array().told("no parameters in AWS's answer")? {
                let (name, value) = (parameter["Name"].as_str(), parameter["Value"].as_str());
                let (name, value) = name.zip(value).told("half a parameter in AWS's answer")?;
                found.insert(name.into(), value.trim().into());
            }
        }
        Ok(found)
    }

    /// What the AWS command answers. Of its error text only the error's code is told.
    fn ask(&self, arguments: &[&str]) -> Result<Value> {
        let done = Command::new(&self.0)
            .args([
                "--output",
                "json",
                "--cli-connect-timeout",
                "5",
                "--cli-read-timeout",
                "20",
            ])
            .args(arguments)
            .output()
            .told("the aws command")?;
        let what = format!("aws {} {}", arguments[0], arguments[1]);
        if !done.status.success() {
            let text = String::from_utf8_lossy(&done.stderr);
            let code = text
                .split_once("An error occurred (")
                .and_then(|(_, rest)| rest.split_once(')'));
            let code = code
                .map(|(code, _)| code)
                .filter(|code| code.bytes().all(|b| b.is_ascii_alphanumeric()));
            let exit = done.status.code().unwrap_or(-1);
            return Err(Fault::new(format!(
                "{what}: {}, exit {exit}",
                code.unwrap_or("no code")
            )));
        }
        serde_json::from_slice(&done.stdout).told(&what)
    }
}

/// Whether it wrote: not if the file already says this. Readers see the old file or the new one, and never a part.
fn write(path: &Path, text: &str) -> Result<bool> {
    if fs::read_to_string(path).is_ok_and(|now| now == text) {
        return Ok(false);
    }
    let whole = |file: &mut tempfile::NamedTempFile| {
        file.write_all(text.as_bytes())?;
        file.as_file().set_permissions(fs::Permissions::from_mode(0o600)) // only its owner may read it
    };
    let what = format!("writing {}", path.display());
    let mut file = tempfile::NamedTempFile::new_in(path.parent().told("no directory")?).told(&what)?;
    whole(&mut file).told(&what)?;
    file.persist(path).told(&what)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"
scan = "127.0.0.1:1"
models = "@/list.yaml"
directory = "@"
[agentgateway]
[callers.stays]
token = "stays"
[callers.leaves]
token = "leaves"
[providers."api.example"]
address = "https://api.example"
kind = "openai"
key = "key"
[providers."sign-in.example"]
address = "https://sign-in.example"
kind = "anthropic"
sign_in = {address = "https://sign-in.example", audience = "x", ids = "ids"}
[plans.a-plan]
address = "https://plan.example"
kind = "openai"
keywords = []
program = "codex"
sign_in = "ey"
usage = "s3://example/usage"
"#;

    #[test]
    fn what_aws_no_longer_has_is_not_used_and_what_it_cannot_say_changes_no_key() {
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name);
        fs::write(at("list.yaml"), "models: []").unwrap();
        // It answers with the file `ssm` or `s3`, and fails without one.
        let program = "#!/bin/sh\nfor a; do case $a in ssm|s3) exec cat \"$(dirname \"$0\")/$a\";; esac; done\n";
        fs::write(at("aws"), program).unwrap();
        fs::set_permissions(at("aws"), fs::Permissions::from_mode(0o700)).unwrap();
        let has = |names: &[&str]| {
            // The ids of the sign-in are no object: that fails, and must not end the thread.
            let value = |name: &str| {
                if name == "ids" {
                    "\"text\"".into()
                } else {
                    format!("{name}-0123456789abcdef")
                }
            };
            let all: Vec<_> = names.iter().map(|n| json!({"Name": n, "Value": value(n)})).collect();
            fs::write(at("ssm"), json!({"Parameters": all}).to_string()).unwrap();
        };
        let usage = r#"{"utc": "2028-01-05T11:00:00Z", "weekly": {"used_percent": 1,
            "week_start": "2028-01-03T00:00:00Z", "resets_at": "2028-01-10T00:00:00Z"}}"#;
        fs::write(at("s3"), usage).unwrap();
        let mut upkeep = Upkeep::new(toml::from_str(&CONFIG.replace('@', folder.path().to_str().unwrap())).unwrap());
        upkeep.aws = Aws(at("aws"));
        let mut round = || {
            upkeep.read = None;
            let failed: Vec<_> = upkeep.once().iter().map(Fault::to_string).collect();
            let settings: Value = serde_json::from_str(&fs::read_to_string(at("settings.json")).unwrap()).unwrap();
            let keys = settings["llm"]["policies"]["apiKey"]["keys"].as_array().unwrap().len();
            (keys, at("api.example.key").exists(), upkeep.records.len(), failed)
        };
        let ids = "sign-in at sign-in.example: its ids: JSON, line 1 column 6".to_owned();

        has(&["stays", "leaves", "key", "ids"]);
        assert_eq!(round(), (2, true, 1, vec![ids.clone()]));

        has(&["stays", "ids"]);
        fs::remove_file(at("settings.json")).unwrap();
        let gone = ["key", "leaves"].map(|name| format!("no parameter {name}"));
        assert_eq!(round(), (1, false, 1, [vec![ids.clone()], gone.to_vec()].concat()));

        has(&["stays", "leaves", "key", "ids"]);
        round();
        fs::remove_file(at("ssm")).unwrap();
        fs::remove_file(at("s3")).unwrap();
        let away = [
            "aws ssm get-parameters: no code, exit 1",
            "the use of a-plan: aws s3 cp: no code, exit 1",
        ];
        assert_eq!(
            round(),
            (2, true, 0, [away.map(str::to_owned).to_vec(), vec![ids]].concat())
        );
    }
}
