# krepis-router

What [agentgateway](https://agentgateway.dev) lacks for our model router. It runs beside agentgateway, which does everything else.

| File | What it does |
|---|---|
| `src/scan.rs`, `src/rules.rs` | takes secrets out of each request with [Kingfisher](https://github.com/mongodb/kingfisher), by its own rules, those of gitleaks and ours. A request that can't be scanned is refused |
| `src/serve.rs` | answers agentgateway over Envoy's external processing protocol. An empty provider account becomes a 402, whatever status the provider gave |
| `src/settings.rs` | writes agentgateway's settings from the model list and the callers |
| `src/plan.rs` | says of each subscription whether new work may start on it, in the header `krepis-plan-usage` of `/v1/models`. `krepis-plan-models` beside it names what each has |
| `src/upkeep.rs` | every minute: keys, usage and settings again, and a new token where a provider takes a proof of the server's role instead of a key |

Start it with `krepis-router config.toml`; `src/config.rs` explains each setting. It needs the AWS command. Keys stand only in files that nobody else may read, and never in its log. `KF_RULE_CACHE_DIR` keeps the compiled rules, so that a start takes two seconds and not sixteen. While AWS is away, the last keys and settings serve.

Every krepis release has the program as a wheel, and `gateway-host.lock` to install it from. Before a push: `cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release`

`rules/gitleaks.toml` is gitleaks' own file (MIT). To update it, put the file of a newer release in its place.
