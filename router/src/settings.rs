//! agentgateway's settings, from the model list, the callers and how each plan stands.

use crate::{
    config::{Config, Kind, Plan},
    fault::{Fault, Result, Told},
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// A caller presents its key here, or in Authorization if no sign-in of its own is there.
const KEY_HEADER: &str = "x-litellm-api-key";

/// The model list, with each `<<` put in its place. The library does that too, but not for one inside another.
pub fn models(text: &str) -> Result<Value> {
    let list: serde_yaml_ng::Value = serde_yaml_ng::from_str(text).told("the model list")?;
    Ok(merged(serde_json::to_value(list).told("the model list")?))
}

fn merged(value: Value) -> Value {
    match value {
        Value::Array(items) => items.into_iter().map(merged).collect(),
        Value::Object(fields) => {
            let mut fields: Map<_, _> = fields.into_iter().map(|(key, value)| (key, merged(value))).collect();
            let from = match fields.shift_remove("<<") {
                Some(Value::Array(from)) => from,
                Some(one) => vec![one],
                None => Vec::new(),
            };
            for from in from {
                for (key, value) in from.as_object().into_iter().flatten() {
                    fields.entry(key).or_insert_with(|| value.clone()); // the first that names a field wins
                }
            }
            Value::Object(fields)
        }
        other => other,
    }
}

/// The file with a provider's key, or with the token that stands for one.
pub fn key_file(directory: &Path, host: &str) -> String {
    directory.join(format!("{host}.key")).to_string_lossy().into_owned()
}

/// `tokens` by caller: one without a token is not let in. `usable` are the hosts that we have a key for: no other host's
/// models are served. `plans` as `plan::standing` says.
pub fn render(
    config: &Config,
    list: &Value,
    database: Option<&str>,
    tokens: &BTreeMap<String, String>,
    usable: &BTreeSet<String>,
    plans: &BTreeMap<String, Value>,
) -> Result<Value> {
    let mut models = Vec::new();
    // What a plan's sign-in asks for is never billed to a key.
    let no_plan: Vec<_> = config.plans.values().map(|p| json!({"deny": format!(r#""authorization" in request.headers && request.headers["authorization"].startsWith({})"#, bearer(p))})).collect();
    let mut prices = Map::new();
    let mut live = Vec::new();
    // Claude Code calls smaller models of its own choice too, so its plan has all of them.
    let mut offered = Map::new();
    for (name, plan) in &config.plans {
        for keyword in &plan.keywords {
            let model = version(list, keyword).told(&format!("{name}: no version of {keyword}"))?;
            offered.insert(format!("{keyword}-plan"), json!({"mode": name, "model": model}));
            if plan.kind == Kind::Openai {
                models.push(plan_model(config, name, plan, model));
            }
        }
        if plan.kind == Kind::Anthropic {
            models.push(plan_model(config, name, plan, "claude-*"));
        }
    }
    for row in list["models"].as_array().told("no models")? {
        let (id, status) = (text(row, "id")?, text(row, "status")?);
        if status != "active" || row["chaos_probe"] == true {
            continue;
        }
        let host = text(row, "upstream_host")?;
        let provider = config.providers.get(host).told(&format!("{id}: no provider {host}"))?;
        if !usable.contains(host) {
            continue;
        }
        let named = text(row, "model")?;
        let model = named.strip_prefix("responses/").unwrap_or(named);
        let mut entry = json!({"name": id, "provider": kind(provider.kind), "requestTransformation": {"remove": [KEY_HEADER]},
            "params": {"model": model, "baseUrl": provider.address}, "defaults": defaults(row, provider.kind)});
        let mut rules = no_plan.clone();
        let barred = barred(config, list, id);
        if !barred.is_empty() {
            rules.push(json!({"deny": format!("apiKey.name in {}", json!(barred))}));
        }
        if !rules.is_empty() {
            entry["authorization"] = json!({"rules": rules});
        }
        let file = json!({"file": key_file(&config.directory, host)});
        if provider.sign_in.is_some() {
            entry["auth"] =
                json!({"key": {"value": file, "location": {"header": {"name": "authorization", "prefix": "Bearer "}}}});
            entry["requestTransformation"]["set"] = json!({"anthropic-beta":
                r#""anthropic-beta" in request.headers ? request.headers["anthropic-beta"] + ",oauth-2025-04-20" : "oauth-2025-04-20""#});
        } else {
            entry["params"]["apiKey"] = file;
        }
        if provider.kind == Kind::Anthropic {
            // Anthropic caches only what a request marks.
            entry["promptCaching"] = json!({"cacheSystem": true, "cacheMessages": true});
        }
        if provider.kind == Kind::Openai && row["params"]["store"] == false {
            // What isn't kept there has to come back with the next request. Its chat API refuses this field.
            entry["transformation"] = json!({"include":
                r#"!request.path.endsWith("/responses") || "include" in llmRequest ? llmRequest.include : ["reasoning.encrypted_content"]"#});
        }
        models.push(entry);
        live.push(id);
        let of_kind = prices
            .entry(catalog(provider.kind))
            .or_insert_with(|| json!({"models": {}}));
        of_kind["models"][model] = price(row, provider.kind)?;
    }
    let mut groups = Vec::new();
    for (name, members) in list["model_groups"].as_object().into_iter().flatten() {
        let targets: Vec<_> = members
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| live.iter().any(|id| *m == id))
            .enumerate()
            .map(|(order, model)| json!({"model": model, "priority": order}))
            .collect();
        if !targets.is_empty() {
            groups.push(json!({"name": name, "routing": {"failover": {"targets": targets}}}));
        }
    }
    let mut out: Value = serde_json::to_value(&config.agentgateway).told("agentgateway")?;
    let object = out.as_object_mut().told("agentgateway")?;
    let general = object.entry("config").or_insert_with(|| json!({}));
    general["modelCatalog"] = json!([{"inline": {"providers": prices}}]);
    general["storage"] = json!({"mode": "readOnly"}); // else agentgateway writes to this file too
    general["standardAttributes"] = json!({"user": "apiKey.name"});
    if let Some(database) = database {
        general["database"] = json!({"url": database});
        object.insert(
            "frontendPolicies".into(),
            json!({"accessLog": {"database": {"llm": "metadata"}}}),
        );
    }
    if object.contains_key("llm") {
        return Err(Fault::new("agentgateway: llm is written here"));
    }
    object.insert("llm".into(), json!({"models": models, "virtualModels": groups, "policies": {
        "apiKey": {"mode": "strict", "keys": keys(config, tokens, &offered)?, "location": {"expression":
            format!(r#""{KEY_HEADER}" in request.headers ? request.headers["{KEY_HEADER}"] : request.headers["authorization"].substring(7)"#)}},
        "extProc": {"host": config.scan.to_string(), "failureMode": "failClosed", "processingOptions": {"requestBodyMode": "buffered",
            "responseBodyMode": "none", "responseHeaderMode": "send", "allowModeOverride": true, "requestTrailerMode": "skip", "responseTrailerMode": "skip"}},
        "transformations": {"response": {"set": {
            "krepis-plan-usage": on_the_list(&json!(plans)),
            "krepis-plan-models": on_the_list(&Value::Object(offered)),
        }}},
    }}));
    Ok(out)
}

/// A header on the model list only, which a program reads before it starts.
fn on_the_list(value: &Value) -> String {
    format!(
        r#"request.path.endsWith("/v1/models") ? {} : null"#,
        Value::from(value.to_string())
    )
}

/// The callers that may not use a model with our key. A plan's model can have the same name, and a caller of that plan has
/// it on its list for the plan alone.
fn barred<'a>(config: &'a Config, list: &Value, id: &str) -> Vec<&'a str> {
    let names = |pattern: &str| pattern == id || pattern.strip_suffix('*').is_some_and(|start| id.starts_with(start));
    let through_group = |name: &str| {
        let members = list["model_groups"][name].as_array();
        members.is_some_and(|members| members.iter().any(|m| *m == id))
    };
    let may = |models: &Vec<String>| models.iter().any(|m| names(m) || through_group(m));
    config
        .callers
        .iter()
        .filter(|(_, caller)| caller.models.as_ref().is_some_and(|models| !may(models)))
        .map(|(name, _)| name.as_str())
        .collect()
}

fn kind(kind: Kind) -> Value {
    match kind {
        Kind::Anthropic => "anthropic".into(),
        Kind::Openai => "openai".into(),
        Kind::Deepinfra => json!({"custom": {"providerOverride": "deepinfra", "formats": [{"type": "completions"}]}}),
    }
}

fn catalog(kind: Kind) -> &'static str {
    match kind {
        Kind::Anthropic => "anthropic",
        Kind::Openai => "openai",
        Kind::Deepinfra => "deepinfra",
    }
}

/// What a request gets that doesn't say it itself.
fn defaults(row: &Value, kind: Kind) -> Value {
    let params = &row["params"];
    let mut out = Map::new();
    let mut set = |name: &str, value: &Value| {
        if !value.is_null() {
            out.insert(name.into(), value.clone());
        }
    };
    if kind == Kind::Openai {
        // Its Responses API has another name for max_tokens and refuses this one.
        set("store", &params["store"]);
    } else {
        set("max_tokens", &params["max_tokens"]);
        set("reasoning", &params["reasoning"]);
        set("thinking", &params["thinking"]);
    }
    Value::Object(out)
}

/// Dollars for a million tokens, and how the model thinks.
fn price(row: &Value, kind: Kind) -> Result<Value> {
    let rates = |of: &Value| {
        let named = [
            ("input", "cost_per_1m_input"),
            ("output", "cost_per_1m_output"),
            ("cacheRead", "cost_per_1m_cache_read"),
            ("cacheWrite", "cost_per_1m_cache_write"),
        ];
        Value::Object(
            named
                .iter()
                .filter(|(_, from)| of[*from].is_number())
                .map(|(to, from)| ((*to).to_owned(), of[*from].to_string().into()))
                .collect(),
        )
    };
    let mut out = json!({"rates": rates(row)});
    if out["rates"].get("input").is_none() || out["rates"].get("output").is_none() {
        return Err(Fault::new(format!("{}: no price", row["id"])));
    }
    if let Some(above) = row["long_prompt"]["above_tokens"].as_u64() {
        out["tiers"] = json!([{"contextOver": above, "rates": rates(&row["long_prompt"])}]);
    }
    if kind == Kind::Anthropic && !row["thinking"].is_null() {
        // Without it a chat request with an effort becomes a fixed number of thinking tokens.
        out["tags"] = json!(["adaptive_thinking"]);
    }
    Ok(out)
}

/// The version of a keyword that runs now, as its maker names it.
fn version<'a>(list: &'a Value, keyword: &str) -> Option<&'a str> {
    let mut versions = list["keywords"][keyword]["versions"]
        .as_array()?
        .iter()
        .filter(|v| v["until"].is_null());
    let model = versions.next()?["model"].as_str()?;
    Some(model.strip_prefix("responses/").unwrap_or(model))
}

fn bearer(plan: &Plan) -> Value {
    format!("Bearer {}", plan.sign_in).into()
}

/// Only the callers of the plan, only with the maker's own program, and only with a sign-in, which goes on unchanged.
fn plan_model(config: &Config, name: &str, plan: &Plan, model: &str) -> Value {
    let callers: Vec<_> = config
        .callers
        .iter()
        .filter(|(_, caller)| caller.plans.iter().any(|p| p == name))
        .map(|(name, _)| name)
        .collect();
    let rule = format!(
        r#"apiKey.name in {} && request.headers["{KEY_HEADER}"] != "" && request.headers["user-agent"].startsWith({}) && request.headers["authorization"].startsWith({})"#,
        json!(callers),
        json!(plan.program),
        bearer(plan)
    );
    // A model can be there twice, by key and by plan: the sign-in says which.
    let mut out = json!({"name": model, "matches": [{"headers": [{"name": "authorization", "value": {"regex": format!("Bearer {}.*", plan.sign_in)}}]}],
        "params": {"baseUrl": plan.address}, "authorization": {"rules": [{"require": rule}]},
        "auth": {"key": {"expression": r#"request.headers["authorization"].substring(7)"#, "location": {"header": {"name": "authorization", "prefix": "Bearer "}}}},
        "requestTransformation": {"remove": [KEY_HEADER]}});
    if plan.kind == Kind::Anthropic {
        out["provider"] = kind(plan.kind);
        out["passthrough"] = "detect".into();
        // Today's address of this route has a part of its own.
        out["requestTransformation"]["set"] =
            json!({":path": r#"request.path.replace("/v1/anthropic/", "/").replace("/anthropic/", "/")"#});
    } else {
        out["provider"] = json!({"custom": {"providerOverride": "openai", "formats": [{"type": "responses", "path": "/backend-api/codex/responses"}]}});
    }
    out
}

fn keys(config: &Config, tokens: &BTreeMap<String, String>, offered: &Map<String, Value>) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for (name, caller) in &config.callers {
        let Some(token) = tokens.get(name) else { continue };
        if token.len() < 16 {
            return Err(Fault::new(format!("{name}: its token is too short")));
        }
        let hash = Sha256::digest(format!("sk-{token}"))
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let mut key =
            json!({"keyHash": format!("sha256:{hash}"), "metadata": {"name": name, "agentgateway.dev/id": name}});
        for plan in &caller.plans {
            if !config.plans.contains_key(plan) {
                return Err(Fault::new(format!("{name}: no plan {plan}")));
            }
        }
        if let Some(models) = &caller.models {
            let of_plans = offered
                .values()
                .filter(|o| caller.plans.iter().any(|p| o["mode"] == **p))
                .filter_map(|o| o["model"].as_str())
                .map(str::to_owned);
            let claude = caller
                .plans
                .iter()
                .any(|p| config.plans[p].kind == Kind::Anthropic)
                .then(|| "claude-*".to_owned());
            key["allowedModels"] = json!(models.iter().cloned().chain(of_plans).chain(claude).collect::<Vec<_>>());
        }
        out.push(key);
    }
    Ok(out)
}

fn text<'a>(row: &'a Value, field: &str) -> Result<&'a str> {
    row[field].as_str().told(&format!("{}: no {field}", row["id"]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = r#"
defaults: &defaults {status: active, params: {store: false}}
openai: &openai {<<: *defaults, upstream_host: api.openai.com, cost_per_1m_input: 1, cost_per_1m_output: 2}
models:
- {<<: *openai, id: gpt-old-name, model: responses/gpt-sol-1}
- {<<: *openai, id: gpt-sol-1, model: responses/gpt-sol-1}
- {<<: *openai, id: gpt-gone, model: responses/gpt-gone, status: retired}
keywords:
  gpt-sol: {versions: [{model: responses/gpt-sol-0, until: 2028-01-01}, {model: responses/gpt-sol-1}]}
model_groups: {low: [gpt-gone, gpt-old-name]}
"#;
    const CONFIG: &str = r#"
scan = "127.0.0.1:1"
models = "list.yaml"
directory = "/keys"
[agentgateway]
[callers.writer]
token = "writer"
plans = ["a-plan"]
[callers.reader]
token = "reader"
models = ["gpt-old-name"]
[callers.limited]
token = "limited"
plans = ["a-plan"]
models = ["low"]
[providers."api.openai.com"]
address = "https://api.openai.com/v1"
kind = "openai"
key = "openai"
[plans.a-plan]
address = "https://plan.example"
kind = "openai"
keywords = ["gpt-sol"]
program = "codex"
sign_in = "ey"
"#;

    fn rendered() -> Value {
        rendered_with(&["writer", "reader", "limited"], &["api.openai.com"])
    }

    fn rendered_with(callers: &[&str], usable: &[&str]) -> Value {
        let tokens = callers
            .iter()
            .map(|name| ((*name).to_owned(), format!("{name}-0123456789")))
            .collect();
        let usable = usable.iter().map(|host| (*host).to_owned()).collect();
        let plans = [("a-plan".to_owned(), json!({"open": true}))].into();
        render(
            &toml::from_str(CONFIG).unwrap(),
            &models(LIST).unwrap(),
            None,
            &tokens,
            &usable,
            &plans,
        )
        .unwrap()
    }

    fn named<'a>(settings: &'a Value, name: &str) -> Vec<&'a Value> {
        settings["llm"]["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["name"] == name)
            .collect()
    }

    #[test]
    fn a_call_with_a_plans_sign_in_is_never_billed_to_a_key() {
        let settings = rendered();
        let [plan, by_key] = named(&settings, "gpt-sol-1")[..] else {
            panic!("one by plan, then one by key")
        };
        assert_eq!(plan["matches"][0]["headers"][0]["value"]["regex"], "Bearer ey.*");
        assert!(plan["params"]["apiKey"].is_null());
        for model in [by_key, named(&settings, "gpt-old-name")[0]] {
            assert!(
                model["authorization"]["rules"][0]["deny"]
                    .as_str()
                    .unwrap()
                    .contains(r#"startsWith("Bearer ey")"#)
            );
        }
    }

    fn keys_of(settings: &Value) -> &Vec<Value> {
        settings["llm"]["policies"]["apiKey"]["keys"].as_array().unwrap()
    }

    #[test]
    fn a_model_that_a_caller_has_by_plan_alone_is_not_served_to_it_by_our_key() {
        let settings = rendered();
        assert_eq!(keys_of(&settings)[0]["allowedModels"], json!(["low", "gpt-sol-1"]));
        let denied = |name| named(&settings, name).last().unwrap()["authorization"]["rules"][1].clone();
        assert_eq!(
            denied("gpt-sol-1"),
            json!({"deny": r#"apiKey.name in ["limited","reader"]"#})
        );
        assert!(denied("gpt-old-name").is_null()); // one has it by name, the other in a group
    }

    #[test]
    fn a_caller_or_provider_whose_key_is_gone_is_served_no_more() {
        let settings = rendered_with(&["writer"], &[]);
        assert_eq!(keys_of(&settings).len(), 1);
        assert_eq!(settings["llm"]["models"].as_array().unwrap().len(), 1); // the plan's, which needs no key of ours
    }

    #[test]
    fn a_caller_without_a_plan_has_only_its_models() {
        let settings = rendered();
        assert_eq!(keys_of(&settings)[1]["allowedModels"], json!(["gpt-old-name"]));
        assert!(
            named(&settings, "gpt-sol-1")[0]["authorization"]["rules"][0]["require"]
                .as_str()
                .unwrap()
                .starts_with(r#"apiKey.name in ["limited","writer"]"#)
        );
    }

    #[test]
    fn a_streamed_answer_is_not_held_back() {
        // agentgateway reads a whole answer as soon as an expression names its body.
        assert!(!rendered().to_string().contains("response.body"));
    }

    #[test]
    fn a_retired_model_is_not_served() {
        let settings = rendered();
        assert!(named(&settings, "gpt-gone").is_empty());
        assert_eq!(
            settings["llm"]["virtualModels"][0]["routing"]["failover"]["targets"],
            json!([{"model": "gpt-old-name", "priority": 0}])
        );
    }
}
