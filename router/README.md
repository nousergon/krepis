# krepis-router

The secret scan of our next model router. It runs beside [agentgateway](https://agentgateway.dev), which does everything else and asks this program about each request before a provider gets it.

| File | What it does |
|---|---|
| `src/scan.rs`, `src/rules.rs` | takes secrets out of a request with [Kingfisher](https://github.com/mongodb/kingfisher), by its own rules, those of gitleaks and ours. A request that can't be scanned is refused |
| `src/walk.rs` | the one way through a request, for looking and for taking out. It also goes into JSON inside a text |
| `src/serve.rs` | answers agentgateway over Envoy's external processing protocol |
| `src/random_test.rs` | random requests, each of which has to leave without any part of its secrets |
| `src/fault.rs` | what may be said about a failure: our own words and the kind of error, never its text |

A secret is looked for in each text, name and number of a request, at every level of JSON inside a text. Not found: one that is spread over several fields of the request itself, and one that only a person could tell from an ordinary word. Its callers are our own programs, so it guards against a secret that slipped into their text, not against a caller who hides one.

Start it with `krepis-router 127.0.0.1:8982`. In agentgateway's settings, `llm.policies.extProc` names that address, with `failureMode: failClosed`, `processingOptions: {requestBodyMode: buffered, responseBodyMode: none, responseHeaderMode: skip}`. It is ready when its address answers and its log says `ready`; without it agentgateway refuses every request. `KF_RULE_CACHE_DIR` keeps the compiled rules (about 6 MB), so that a start takes two seconds and not sixteen. Each start also needs a writable `TMPDIR`: it writes the translated rules to temporary files, which hold no secret, and deletes them. It writes nothing else.

Before a push: `cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release`. After a change to the scan, let the random requests run longer, with `ROUTER_RANDOM_SECONDS=300` and another `ROUTER_RANDOM_SEED`.

`rules/gitleaks.toml` is gitleaks' own file (MIT). To update it, put the file of a newer release in its place.
