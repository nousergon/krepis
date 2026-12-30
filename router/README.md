# krepis-scan

The secret scan of the model router. [agentgateway](https://agentgateway.dev) is the router: it knows the callers, the models and the keys. Before a request leaves, it asks this program (its `extAuthz` over HTTP), and this program asks [Kingfisher](https://github.com/mongodb/kingfisher), a library with its own rules. Neither offers the other half.

- A request with a secret is refused with 400 and the names of the rules, never changed. If the scan can't answer, the request isn't sent.
- With `krepis-scan rules.toml plans.json` it also refuses new work on a subscription at its limit, with 429 and the time when it opens again. `krepis.gateway_plans` writes that file. A task that has begun goes on until the plan is full.
- `rules.toml` is what we add to Kingfisher's own rules at its default confidence, medium.
- It writes one line per refusal: the caller, the size and the rules, never a word of the request.
- It listens on the socket that systemd hands it, with `Accept=no` in the socket's unit.

Each release of krepis carries it as `krepis-scan.tar.gz`, built by `build.sh`.
