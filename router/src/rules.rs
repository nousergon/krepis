//! Every rule the scan uses: Kingfisher's own, and gitleaks' with ours, in the form that Kingfisher reads.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::{Confidence, Rules};
use kingfisher_scanner::get_builtin_rules;
use serde::{Deserialize, de::IgnoredAny};
use std::io::Write;
use toml::{Table, Value};

/// gitleaks 8.30.1, as released (MIT).
const GITLEAKS: &str = include_str!("../rules/gitleaks.toml");
/// Our own, which the Python scan and other repositories read too.
const OURS: &str = include_str!("../../src/krepis/dlp_config/gitleaks-custom.toml");
/// Those that exist only here.
const EXTRA: &str = include_str!("../rules/extra.toml");

pub fn all() -> Result<Rules> {
    let mut rules = get_builtin_rules(Some(Confidence::Low)).map_err(|_| Fault::new("Kingfisher's rules"))?;
    // A later rule replaces an earlier one with the same id, as in gitleaks.
    for (name, text) in [("gitleaks", GITLEAKS), ("nousergon", OURS), ("extra", EXTRA)] {
        let text = translated(text).map_err(|fault| Fault::new(format!("{name} rules: {fault}")))?;
        let mut file = tempfile::Builder::new().suffix(".toml").tempfile().told("rules")?; // this format is read from files only
        file.write_all(text.as_bytes()).told("rules")?;
        let read = Rules::from_toml_file(file.path(), Confidence::Low);
        rules.update(read.map_err(|_| Fault::new(format!("{name} rules")))?);
    }
    Ok(rules)
}

/// A file of gitleaks' rules. A field that isn't here is an error: a wrong name must not leave a rule out unseen.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct File {
    rules: Vec<Rule>,
    /// What gitleaks never reports. Without it more is found, not less.
    #[serde(rename = "allowlist")]
    _allowlist: Option<Allowlist>,
    #[serde(rename = "title")]
    _title: Option<IgnoredAny>,
    #[serde(rename = "minVersion")]
    _min_version: Option<IgnoredAny>,
    #[serde(rename = "extend")]
    _extend: Option<Extend>,
}

/// gitleaks' own rules are always read here.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Extend {
    #[serde(rename = "useDefault")]
    _use_default: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Rule {
    id: String,
    regex: Option<String>,
    path: Option<String>,
    entropy: Option<f64>,
    secret_group: Option<u32>,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    allowlists: Vec<Allowlist>,
    #[serde(rename = "description")]
    _description: Option<IgnoredAny>,
    #[serde(rename = "tags")]
    _tags: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Allowlist {
    #[serde(default)]
    regex_target: Target,
    #[serde(default)]
    regexes: Vec<String>,
    #[serde(default)]
    stopwords: Vec<String>,
    paths: Option<IgnoredAny>,
    condition: Option<IgnoredAny>,
    #[serde(rename = "description")]
    _description: Option<IgnoredAny>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Target {
    #[default]
    Secret,
    Match,
    Line,
}

/// gitleaks' `entropy` and `allowlists` become a filter, which is true for a finding to drop.
/// An allowlist that depends on a file's path never applies to a request, and is left out.
fn translated(text: &str) -> Result<String> {
    let mut rules = Vec::new();
    let file = toml::from_str::<File>(text).told("not gitleaks' form")?;
    if file.rules.is_empty() {
        return Err(Fault::new("a file without a rule"));
    }
    for rule in file.rules {
        let Some(regex) = rule.regex else {
            rule.path.told("a rule looks at nothing")?;
            continue; // it looks only at a file's name
        };
        let mut drop = Vec::new();
        if let Some(least) = rule.entropy {
            drop.push(format!("entropy(finding[\"secret\"]) <= {least:?}"));
        }
        for list in rule.allowlists.iter().filter(|list| list.paths.is_none()) {
            if list.condition.is_some() {
                return Err(Fault::new("an allowlist with a condition"));
            }
            let target = match list.regex_target {
                Target::Secret => "secret",
                Target::Match => "match",
                Target::Line => continue, // a request has no lines of a file; the rule finds more, not less
            };
            if let Some(regexes) = quoted(&list.regexes) {
                drop.push(format!("matchesAny(finding[\"{target}\"], [{regexes}])"));
            }
            if let Some(words) = quoted(&list.stopwords) {
                drop.push(format!("containsAny(finding[\"secret\"], [{words}])"));
            }
        }
        let mut out = Table::from_iter([
            ("id".into(), Value::from(rule.id.clone())),
            ("description".into(), Value::from(rule.id)),
            ("regex".into(), Value::from(regex)),
        ]);
        if let Some(group) = rule.secret_group {
            out.insert("secretGroup".into(), group.into());
        }
        if !rule.keywords.is_empty() {
            let words: Vec<_> = rule.keywords.iter().map(|word| word.to_lowercase()).collect();
            out.insert("keywords".into(), words.into());
        }
        if !drop.is_empty() {
            out.insert("filter".into(), Value::from(format!("({})", drop.join(") || ("))));
        }
        rules.push(Value::Table(out));
    }
    toml::to_string(&Table::from_iter([("rules".into(), Value::Array(rules))])).told("rules")
}

/// The strings of a list as literals of the filter language. One that holds a backtick has no literal; without
/// it the rule finds more, not less.
fn quoted(list: &[String]) -> Option<String> {
    let texts: Vec<_> = list
        .iter()
        .filter(|t| !t.contains('`'))
        .map(|t| format!("`{t}`"))
        .collect();
    (!texts.is_empty()).then(|| texts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_rule_of_gitleaks_or_ours_is_left_out() {
        let loaded = all().unwrap();
        for text in [GITLEAKS, OURS, EXTRA] {
            for rule in text.parse::<Table>().unwrap()["rules"].as_array().unwrap() {
                let id = rule["id"].as_str().unwrap();
                let there = loaded.rules.contains_key(&format!("custom.{id}"));
                assert_eq!(there, id != "pkcs12-file", "{id}"); // the only one that looks at a file's name
            }
        }
    }

    #[test]
    fn a_rule_that_is_written_wrong_is_no_rule_left_out() {
        for wrong in [
            "",
            "rules = 1",
            "[[rules]]\nid = 'a'",
            "[[rules]]\nid = 'a'\npath = 'b'\nregx = 'c'",
            "[[rules]]\nid = 'a'\nregex = ['b']",
            "[[rules]]\nid = 'a'\nregex = 'b'\n[[rule]]\nid = 'c'\nregex = 'd'",
            "[[rules]]\nid = 'a'\nregex = 'b'\n[[rules.allowlists]]\nregexTarget = 'secrets'",
            "rules = []\n[extend]\nuseDefaults = true",
            "rules = []\n[allowlist]\nregex = ['a']",
        ] {
            assert!(translated(wrong).is_err(), "{wrong}");
        }
    }
}
