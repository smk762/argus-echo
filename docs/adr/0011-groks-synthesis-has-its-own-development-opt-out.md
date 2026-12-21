---
status: proposed
date: 2026-12-17
deciders: [smk762]
supersedes: [8]
superseded-by: []
tags: [engines, hosted, security, api]
---

# 0011. Grok's synthesis has its own development opt-out, `GROK_SYNTHESIS_INSECURE`

## Context and problem

ADR-0008 closed Grok's billed `POST /synthesise` and `POST /synthesise/stream` behind the clone routes' named consumer
tokens (`ECHO_CLONE_TOKENS`), with `503` while none is configured "unless `ECHO_CLONE_INSECURE=1`". That opt-out is
named for cloning. An operator who sets it to try cloning locally also opens synthesis, which spends the operator's
xAI credit: the flag's name hides what it opens (fail open, pack-argus-echo-e6e66e14dc).

Everything else in ADR-0008 stands; this record restates it with that one change, because an accepted ADR is never
edited.

## Decision drivers

- A hosted engine's open port costs money (#140, ADR-0008).
- An opt-out must open only what its name says.
- The clone routes already identify callers by a named consumer's token (#121, `ECHO_CLONE_TOKENS`).

## Considered options

1. **A separate, loopback-only opt-out for Grok's synthesis, `GROK_SYNTHESIS_INSECURE`.** Chosen.
2. **Keep `ECHO_CLONE_INSECURE` opening both.** Rejected: setting a cloning flag opens billed synthesis.
3. **No opt-out for synthesis at all.** Rejected: local development without tokens would have no way to synthesise.

## Decision

- On Grok, `POST /synthesise` and `POST /synthesise/stream` take the clone routes' named consumer tokens: a bearer
  token from `ECHO_CLONE_TOKENS`, `401` without one, `503` while none is configured unless
  `GROK_SYNTHESIS_INSECURE=1` (loopback only, like `ECHO_CLONE_INSECURE`). `ECHO_CLONE_INSECURE` never opens
  synthesis. `/health` reports `synthesis_token_required`. `engines/grok/tests/test_clone_auth.py` and
  `tests/test_repo_rules.py::test_groks_synthesis_routes_take_the_consumer_token` enforce it.
- Synthesis on Miso, XTTS and Qwen stays open. docs/api.md says how Grok differs.
- `GROK_DAILY_CHARS` defaults to 250,000 characters a UTC day (about $3.75), still one total for the engine.
- Miso, XTTS, Qwen and Whisper gate `/admin/*` with cortex's `admin_bearer`, reading the listen address from
  `UVICORN_HOST`. `ARGUS_ADMIN_INSECURE` never applies in a container, and compose does not pass it through.

## Consequences

- Good: setting the cloning opt-out no longer opens billed synthesis.
- Bad: a local Grok setup that relied on `ECHO_CLONE_INSECURE=1` for synthesis must set `GROK_SYNTHESIS_INSECURE=1`.
- Bad (from ADR-0008): a client that switches its TTS URL to Grok must also send a token, which narrows ADR-0007.
- Bad (from ADR-0008): one variable, `ECHO_CLONE_TOKENS`, opens both cloning and Grok's synthesis for a consumer;
  its name says only the first. The development opt-outs are now separate.
- Gap: the budget is per engine, not per consumer, and is kept in memory (#139).

## When to revisit

When a consumer needs synthesis without clone rights, or a per-consumer budget (#139). If cortex gains a named-consumer
check, the copied guard moves there.

## Sources

- ADR-0008 and its sources (#140, #139, #121, #180).
- pack-argus-echo-e6e66e14dc: `ECHO_CLONE_INSECURE` opened Grok's synthesis.
