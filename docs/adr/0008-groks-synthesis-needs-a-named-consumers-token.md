---
status: accepted
date: 2026-12-14
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, hosted, security, api]
---

# 0008. Grok's synthesis needs a named consumer's token; `/admin/*` takes cortex's gate

## Context and problem

Every utterance on the Grok engine is billed to the operator's xAI team, and `POST /synthesise` and
`POST /synthesise/stream` were unauthenticated, like every echo synthesis route. Anyone who could reach the port could
spend the credit (#140). Three things bounded it: the loopback bind, `GROK_MAX_CHARS` per request, and the daily
character budget #138 added with a default of 1,000,000 that no maintainer had chosen (#139).

Separately, argus-cortex 0.21 added `auth.admin_bearer`, one reference for the admin opt-out six repos had written
by hand, echo among them (ai-code-auditor#771; cortex `docs/paved-roads.md` section 3).

## Decision drivers

- A hosted engine's open port costs money; a GPU engine's costs only its owner's GPU time (#140).
- The clone routes already identify callers by a named consumer's token (#121, `ECHO_CLONE_TOKENS`).
- ADR-0007's promise that a consumer switches engines by URL alone.
- One admin gate across the suite, so one suite rule can check it (cortex 0.21 changelog).

## Considered options

For Grok's synthesis (#140):

1. **Leave it open** and rely on the bind and the budget. Rejected by the owner.
2. **An opt-in token**, open when unset. Rejected: still open by default.
3. **Closed by default, with the clone routes' named consumer tokens.** Chosen.
4. **Leave auth to a gateway.** Rejected as the only answer: the engine stays open to whatever reaches it directly.

For the budget default (#139): keep 1,000,000, lower it, or `0`. The owner chose 250,000.

## Decision

- On Grok, `POST /synthesise` and `POST /synthesise/stream` take the clone routes' named consumer tokens: a bearer
  token from `ECHO_CLONE_TOKENS`, `401` without one, `503` while none is configured unless
  `GROK_SYNTHESIS_INSECURE=1` (loopback only, like `ECHO_CLONE_INSECURE`). `ECHO_CLONE_INSECURE`, named for cloning,
  never opens synthesis: an operator who sets it to try cloning locally must not also open billed synthesis
  (amended 2026-12-17). `/health` reports `synthesis_token_required`. `engines/grok/tests/test_clone_auth.py` and
  `tests/test_repo_rules.py::test_groks_synthesis_routes_take_the_consumer_token` enforce it.
- Synthesis on Miso, XTTS and Qwen stays open. docs/api.md says how Grok differs.
- `GROK_DAILY_CHARS` defaults to 250,000 characters a UTC day (about $3.75), still one total for the engine.
- Miso, XTTS, Qwen and Whisper gate `/admin/*` with cortex's `admin_bearer`, reading the listen address from
  `UVICORN_HOST`. The hand-written opt-out is gone, so `ARGUS_ADMIN_INSECURE` never applies in a container, and
  compose no longer passes it through.

## Consequences

- Good: reaching the Grok port no longer spends the operator's credit, and each call is logged with its consumer.
- Bad: this narrows ADR-0007. A client that switches its TTS URL to Grok must also send a token; argus-mask,
  agent-composer and the Wyoming bridge each need one.
- Bad: one variable, `ECHO_CLONE_TOKENS`, now opens both cloning and Grok's synthesis for a consumer; its name says
  only the first. The development opt-outs are separate: `ECHO_CLONE_INSECURE` for cloning,
  `GROK_SYNTHESIS_INSECURE` for Grok's synthesis.
- Bad: a compose deployment that relied on `ARGUS_ADMIN_INSECURE=1` must set `ARGUS_ADMIN_TOKEN`.
- Gap: the budget is per engine, not per consumer, and is kept in memory (#139).

## When to revisit

When a consumer needs synthesis without clone rights, or a per-consumer budget (#139). If cortex gains a named-consumer
check, the copied guard moves there.

## Sources

- #140 and #139 (2026-12), the two decisions and their options; the owner's choices on 2026-12-14 (#180).
- #121, the clone routes' named consumer tokens.
- argus-cortex 0.21.0 changelog and `docs/paved-roads.md` section 3; ai-code-auditor#771.
