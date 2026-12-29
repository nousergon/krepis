# krepis-router

The secret scan of our next model router. It runs beside [agentgateway](https://agentgateway.dev), which does everything else and asks this program about each request before a provider gets it.

| File | What it does |
|---|---|
| `src/scan.rs` | takes secrets out of a request |
| `src/rules.rs` | the rules for it: those of [Kingfisher](https://github.com/mongodb/kingfisher), of gitleaks and ours |
| `src/serve.rs` | answers agentgateway over Envoy's external processing protocol |
| `src/fault.rs` | what may be said about a failure: our own words and the kind of error, never its text |

A request in which no rule finds a secret is left as it came. Otherwise the secret is cut out of every text that holds it, and the result is scanned again. A text that shares a finding with its neighbours, such as a key whose lines are a list, is replaced as a whole, wherever it stands. What can't be redacted like this is refused with 400 and the reason: a secret in the name of a field or in a field that the provider checks, one whose cut would lose a field or an element of a tool's arguments, a body with a field that is there twice, one with more than a million values, or a scan longer than two minutes.

It is there for a secret that slipped into the text of our own programs, not against a caller who hides one. Like `krepis.session_dlp` for LiteLLM, it cuts out only what a rule calls a secret, and it does not look for one in numbers, or for one that is escaped or encoded in another way than its rule knows.

Start it with `krepis-router 127.0.0.1:8982`. In agentgateway's settings, `llm.policies.extProc` names that address, with `failureMode: failClosed`, `processingOptions: {requestBodyMode: buffered, responseBodyMode: none, responseHeaderMode: skip}`. It is ready when its address answers; without it agentgateway refuses every request. It scans a made-up secret before it answers, and every minute after that. When that isn't found within five minutes, or after another failure that isn't a request's, it logs `failed` and ends. So a check of the address is enough to alert on, and something has to start the program again.

It reads plain JSON and zstd, which Codex sends on a ChatGPT plan, up to 32 MB, and scans two requests at once while others wait. Five of the heaviest requests that we could think of at once took less than 1.1 GB. `KF_RULE_CACHE_DIR` keeps the compiled rules (about 6 MB), so that a start takes two seconds and not sixteen. Each start also needs a writable `TMPDIR`: it writes the translated rules to temporary files, which hold no secret, and deletes them.

Before a push: `cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release`.

`rules/gitleaks.toml` is gitleaks' own file (MIT). To update it, put the file of a newer release in its place.
