//! Every rule the scan uses: Kingfisher's own, and gitleaks' with ours, in the form that Kingfisher reads.

use crate::fault::{Fault, Result, Told};
use kingfisher_rules::{Confidence, Rules};
use kingfisher_scanner::get_builtin_rules;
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

/// gitleaks' `entropy` and `allowlists` become a filter, which is true for a finding to drop.
/// An allowlist that depends on a file's path never applies to a request, and is left out.
fn translated(text: &str) -> Result<String> {
    let mut rules = Vec::new();
    for rule in text
        .parse::<Table>()
        .told("not TOML")?
        .get("rules")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(regex) = rule.get("regex") else { continue }; // it looks only at a file's name
        let id = rule.get("id").and_then(Value::as_str).told("a rule has no id")?;
        let mut drop = Vec::new();
        if let Some(least) = rule.get("entropy") {
            let least = least
                .as_float()
                .or(least.as_integer().map(|n| n as f64))
                .told("entropy")?;
            drop.push(format!("entropy(finding[\"secret\"]) <= {least:?}"));
        }
        for list in rule.get("allowlists").and_then(Value::as_array).into_iter().flatten() {
            if list.get("paths").is_some() {
                continue;
            }
            if list.get("condition").is_some() {
                return Err(Fault::new("an allowlist with a condition"));
            }
            let target = list.get("regexTarget").and_then(Value::as_str).unwrap_or("secret");
            if let (Some(regexes), "secret" | "match") = (quoted(list.get("regexes")), target) {
                drop.push(format!("matchesAny(finding[\"{target}\"], [{regexes}])"));
            }
            if let Some(words) = quoted(list.get("stopwords")) {
                drop.push(format!("containsAny(finding[\"secret\"], [{words}])"));
            }
        }
        let mut out = Table::from_iter([
            ("id".into(), Value::from(id)),
            ("description".into(), Value::from(id)),
            ("regex".into(), regex.clone()),
        ]);
        if let Some(group) = rule.get("secretGroup") {
            out.insert("secretGroup".into(), group.clone());
        }
        if let Some(words) = rule.get("keywords").and_then(Value::as_array) {
            out.insert(
                "keywords".into(),
                words
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_lowercase)
                    .collect::<Vec<_>>()
                    .into(),
            );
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
fn quoted(list: Option<&Value>) -> Option<String> {
    let texts: Vec<_> = list?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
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
                let looks_at_text = rule.get("regex").is_some();
                assert_eq!(
                    loaded.rules.contains_key(&format!("custom.{id}")),
                    looks_at_text,
                    "{id}"
                );
            }
        }
    }
}
