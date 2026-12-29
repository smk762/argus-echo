---
status: accepted
date: 2026-12-15
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, security, api]
---

# 0010. Open clone routes with `ECHO_CLONE_INSECURE` only on a loopback bind

## Context and problem

ADR 0008 closes the clone routes (and Grok's synthesis) with `503` while `ECHO_CLONE_TOKENS` names no consumer,
unless `ECHO_CLONE_INSECURE=1` opens them for local development. That opt-in applied on any bind, including a
container listening on `0.0.0.0`. The suite's admin opt-out does not: `ARGUS_ADMIN_INSECURE` counts only when the
server listens on loopback and `ARGUS_PUBLISHED_BIND` is set and loopback. The clone opt-in was the wider of the two,
so a published engine could be opened by an environment variable meant for a laptop.

## Decision drivers

- One rule for a development opt-out: loopback listener, loopback published bind, or the routes stay closed (the
  admin gate, ADR 0008).
- A configured consumer token must still win over the opt-in (ADR 0008).
- The engines share no code (ADR 0001), so the guard is copied and a repo test keeps the copies the same.

## Considered options

1. **Keep opening the routes on any bind when `ECHO_CLONE_INSECURE=1`.** Rejected: it applies in a container.
2. **The admin opt-out's loopback rule, for every TTS engine's clone guard.** Chosen.
3. **Drop `ECHO_CLONE_INSECURE`.** Rejected: local development still needs an open route while no token is set.

## Decision

- `ECHO_CLONE_INSECURE` (`1`, `true` or `yes`) opens the clone routes, and Grok's synthesis, only when no consumer
  token is configured, the server listens on loopback (`UVICORN_HOST`; unset is every interface) and
  `ARGUS_PUBLISHED_BIND` is set and loopback. Otherwise those routes stay `503`. A configured `ECHO_CLONE_TOKENS`
  still wins. Compose does not pass `ECHO_CLONE_INSECURE` through: it cannot apply in a container.
- This narrows ADR 0008's opt-in. It does not supersede that record: the token requirement, the `401`, and the admin
  gate stand.
- argus-cortex's `consumer_bearer` carries it out (each engine had its own `_clone_insecure` until cortex 0.28). Each engine's `test_clone_auth.py` enforces
  the loopback cases (`test_the_insecure_opt_in_counts_only_on_a_loopback_bind` on Grok and XTTS,
  `test_the_insecure_opt_in_stays_closed_off_a_loopback_bind` on Miso and Qwen).
  `tests/test_repo_rules.py::test_every_tts_engine_guards_its_clone_routes_with_cortexs_consumer_check` checks
  each engine uses it.

## Consequences

- Good: `ECHO_CLONE_INSECURE=1` cannot open clone routes, or Grok's billed synthesis, on a published bind.
- Bad: a hand-run server that set only `ECHO_CLONE_INSECURE=1` now also needs `UVICORN_HOST=127.0.0.1` and
  `ARGUS_PUBLISHED_BIND=127.0.0.1`, as the admin opt-out already required.
- The gap this left, a guard copied per engine, closed when cortex 0.28 gained a named-consumer check (#401).

## When to revisit

If cortex's auth module grows that check, the copied guard moves there. If a development bind needs to be open
without loopback, that is a new decision, not a wider reading of this one.

## Sources

- ADR 0008, the opt-in this narrows, and the admin gate it now matches.
- `engines/grok/grok_server.py` `_clone_insecure`, and the same function in Miso, XTTS and Qwen.
- Each TTS engine's `test_clone_auth.py`; `tests/test_repo_rules.py`.
- `docs/api.md` "Security"; `INVARIANTS.md`, the clone-route row; `CHANGELOG.md` "[Unreleased]".
