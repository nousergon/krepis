# krepis

[![License: MIT](https://img.shields.io/github/license/nousergon/krepis)](LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/krepis)]()
[![Typed](https://img.shields.io/badge/typed-PEP_561-blue.svg)]()
[![Tests](https://github.com/nousergon/krepis/actions/workflows/test.yml/badge.svg)](https://github.com/nousergon/krepis/actions/workflows/test.yml)

**krepis** (Greek κρηπίς — the foundation course a structure stands on) is a
small, typed library of general-purpose Python primitives for building
production data and LLM pipelines on AWS.

## Install

```bash
pip install krepis
```

## What's inside

| Module | Purpose |
|---|---|
| `logging` | Structured logging + the flow-doctor secret-seeding chokepoint |
| `secrets` | SSM-backed secret resolution |
| `secret_exec` | Starts a program with its SSM secrets in its environment: the same process, nothing on disk |
| `alerts` | Telegram / SNS alert routing with S3-marker dedup (incl. CLI) |
| `telegram` | Telegram transport |
| `webpush` | Web Push (VAPID) transport — reaches an installed PWA/site regardless of tab state (`webpush` extra) |
| `email_sender` | SES / SMTP email transport |
| `http_retry` | Bounded-backoff HTTP retry with jitter |
| `locks` | S3 conditional-PUT writer locks |
| `cost` | LLM cost telemetry (token counts × price card → USD) |
| `model_metadata` | `ModelMetadata` value object (per-invocation model + token cost) |
| `anthropic_payload` | Anthropic request-payload construction + validation |
| `metrics` | Typed metric records |
| `trading_calendar` | NYSE trading-day calendar (pure stdlib) |
| `dates` | Calendar / trading-day dual-track date helpers |
| `ec2_spot` | EC2 spot-instance resilience helpers |
| `ssm_dispatcher` | SSM command dispatch |
| `ssm_log_capture` | SSM run-command log capture |
| `usage_pacing` | Linear-pace short-circuit against a rolling reset-window quota |
| `host_jobs` | Renders the systemd units and timers of `llm_usage`, `router_calls`, `router_probes` and `edge_secrets` for `nousergon_lib.host_deploy` |
| `llm_usage` | Daily LLM usage table, by app and model, from `router_calls` and `llm_trace.v1` rows, and its view in schema `console` (`agent-slot-host` extra) |
| `router_calls` | Hourly copy of the router's calls from LiteLLM's spend log into one table of our own columns; it can then clear old ones there (`agent-slot-host` extra) |

### Agent slot defaults

Put `agent_defaults.yaml` and/or `agens-defaults.json` beside the agents directory, inside the
product folder. If `layout.agents_dir` is the product folder itself, put them directly in that
folder. Each file is optional. Shared keys and values can use `{agent}`, `{Agent}`, and `{AGENT}`.
Per-agent mappings merge over the defaults, lists append, and other values replace the defaults.
Keep `slot.secrets` and `live.secrets` in each agent's own `agent.yaml`.

A release must contain the same shared files as its product Git tree. For agents inside the product,
the slot hashes the effective documents, so moving settings to defaults does not change that identity.
On upgrade, a previously byte-hashed release in that layout can receive a new identity once.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
python -m pytest -q
```

A healthy result is all tests passing with coverage ≥ 90%. The merge queue runs them all on
Python 3.12, the version the fleet runs; a pull request runs those that its change can reach.

## Host locks

Each release carries two hash locks for Python 3.12 hosts, compiled from `locks/*.in`:
`router-host.lock` (the LiteLLM router) and `jobs-host.lock` (the scheduled host jobs). Install one with
`pip install --no-deps --require-hashes -r <lock>`.

The next model router needs neither: [`router/`](router/README.md) is a Rust program that runs beside agentgateway, and each
release carries it as a wheel, with `gateway-host.lock` to install it from.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions accepted
under the [DCO](CONTRIBUTING.md) (`git commit -s`).

Part of the [Nous Ergon](https://github.com/nousergon) project.
