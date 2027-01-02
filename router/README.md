# krepis-scan

The secret scan of the model router. [agentgateway](https://agentgateway.dev) is the router: it knows the callers, the models and the keys. Before a request leaves, it asks this program (its `extAuthz` over HTTP), and this program asks [Kingfisher](https://github.com/mongodb/kingfisher), a library with its own rules. Neither offers the other half.

- A request with a secret is refused with 400 and the names of the rules, never changed. If the scan can't answer, the request isn't sent.
- `rules.toml` is what we add to Kingfisher's own rules at its default confidence, medium. Kingfisher's TOML format can only add rules, so the router replaces a built-in rule when ours has its full name. The rule for addresses lets simple passwords and placeholders through, even if the password is real.
- It writes one line per scan refusal: the caller, the size and the rules, never a word of the request.
- An operator can give agents instructions with a line `Instructions version: 0123456789ab` (12 digits of `0-9a-f`). If a request that may go on has that line where instructions stand, the answer has the header `krepis-instructions` with the digits, and agentgateway can log it. Nothing is refused for it.
- It listens on the socket that systemd hands it: `krepis-scan rules.toml`, with `Accept=no` in the socket's unit.
- With `krepis-scan rules.toml plans.json`, it reads the plans after each successful scan on a subscription. Agentgateway’s rate limits count requests or tokens, so its `extAuthz` hook checks the subscription’s own meter here. New work waits until `opens_at` and needs a fresh entry (before `until`). Sessions stay known for an hour after each allowed request, even when `krepis-caller` is missing or empty. A full plan stops even work in progress.

Each release of krepis carries it as `krepis-scan.tar.gz`, built by `build.sh`.
