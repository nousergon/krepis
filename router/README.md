# krepis-router

The secret scan of our next model router. It runs beside [agentgateway](https://agentgateway.dev), which does everything else and asks this program about each request before a provider gets it.

| File | What it does |
|---|---|
| `src/scan.rs`, `src/rules.rs` | takes secrets out of a request with [Kingfisher](https://github.com/mongodb/kingfisher), by its own rules, those of gitleaks and ours. A request that can't be scanned, or would lose a field, is refused |
| `src/room.rs` | runs the scans: no more at once than the memory holds, none longer than two minutes, and one of its own every minute |
| `src/serve.rs` | answers agentgateway over Envoy's external processing protocol |
| `src/fault.rs` | what may be said about a failure: our own words and the kind of error, never its text |

What a rule calls a secret goes from every text, name and number of the request. The scan promises what `krepis.session_dlp` promises for LiteLLM, and no more, because its callers are our own programs: it is there for a secret that slipped into their text, not against a caller who hides one. So it does not:

- put the parts of a secret together that no rule sees as one, or take a rule's finding apart. Of `IbPassword = x`, the rule's finding is the whole line, and a bare `x` elsewhere stays;
- keep every text that was JSON as JSON. Only one that is an object, as a tool's arguments are, stays an object;
- keep the way a request was written. It is sent as the scan read it, and never compressed. It reads zstd, which Codex sends on a ChatGPT plan, and refuses any other compression.

Start it with `krepis-router 127.0.0.1:8982`. In agentgateway's settings, `llm.policies.extProc` names that address, with `failureMode: failClosed`, `processingOptions: {requestBodyMode: buffered, responseBodyMode: none, responseHeaderMode: skip}`. It is ready when its address answers and its log says `ready`; without it agentgateway refuses every request. Every minute it scans a made-up secret. When that isn't found, when a scan is stuck for five minutes, or after any other failure that isn't a request's, it logs `failed` and ends, so that its address stops answering. So a check of the address is enough to alert on, and something has to start the program again.

It scans at most 32 MB of text at once, and other requests wait for their turn. The text is every value with the name before it, and 20 bytes for each, because many small values need much memory. A request of more than that is refused, and so is one that takes longer than two minutes. When 128 MB of requests are there, the next is answered with 503. A scan needs up to 30 times the size of its text, so give the program 2 GB. `KF_RULE_CACHE_DIR` keeps the compiled rules (about 6 MB), so that a start takes two seconds and not sixteen. Each start also needs a writable `TMPDIR`: it writes the translated rules to temporary files, which hold no secret, and deletes them. It writes nothing else.

Before a push: `cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release`.

`rules/gitleaks.toml` is gitleaks' own file (MIT). To update it, put the file of a newer release in its place.
