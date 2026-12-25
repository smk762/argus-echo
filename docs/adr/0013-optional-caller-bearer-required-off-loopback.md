---
status: proposed
date: 2026-12-23
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, security, api]
---

# 0013. An optional caller bearer, required when the bind is not loopback

## Context and problem

docs/api.md said no route except `/admin/*` was authenticated, then clone routes and Grok's synthesis gained
named consumer tokens. Synthesis on Miso, XTTS and Qwen, `/analyze-clips`, `GET /clones` and Whisper's STT
writes stayed open. Anyone who could reach a published port could synthesise or transcribe (#7). Compose
already publishes on `ECHO_BIND` defaulting to loopback, but widening that bind left those routes open.

argus-cortex's service-token decision holds write routes to a service token off loopback. Echo's engines listen on `0.0.0.0`
inside the container, so the published bind (`ECHO_BIND`) is what decides exposure. Clone routes and Grok
synthesis already take `ECHO_CLONE_TOKENS` on `Authorization`; a second bearer on the same header cannot sit
beside them.

## Decision drivers

- Issue #7: an optional bearer for non-admin routes, off by default for local use, required when the bind is
  not loopback.
- Loopback compose defaults and the Wyoming bridges must keep working with no extra setup.
- Shared auth lives in argus-cortex (`check_bearer`); engines do not share code (ADR 0001).
- One `Authorization` header: routes that already take a consumer or admin token keep that check.

## Considered options

1. **Optional `ECHO_API_TOKEN`, open on a loopback published bind while unset, required off loopback.** Chosen.
2. **Always require a token, loopback included.** Rejected: local compose and Wyoming would need setup.
3. **Gate every non-admin route, including clone routes and Grok synthesis.** Rejected: those already take
   `ECHO_CLONE_TOKENS` on the same header.
4. **Leave auth to a gateway.** Rejected as the only answer: a widened bind stays open to whatever reaches it.

## Decision

- `ECHO_API_TOKEN` is an optional caller bearer, checked with argus-cortex `check_bearer`. Reads pass.
  `/admin/*`, the clone routes and Grok's synthesis keep their own tokens.
- On Miso, XTTS and Qwen, a named consumer's `ECHO_CLONE_TOKENS` bearer also satisfies the caller gate, so a
  caller speaking in an owned clone (which requires its owner's consumer token on the same `Authorization`
  header) can authenticate off loopback or when `ECHO_API_TOKEN` is set. `ECHO_API_TOKEN` never satisfies
  clone ownership.
- With `ECHO_API_TOKEN` unset, gated writes stay open when `ARGUS_PUBLISHED_BIND` (compose's `ECHO_BIND`) is
  loopback, and close off loopback (`503` while no token is configured; `401` once `ECHO_API_TOKEN` or, on
  Miso/XTTS/Qwen, `ECHO_CLONE_TOKENS` is set). A set `ECHO_API_TOKEN` is required on loopback too.
- Each engine carries the same copied guard; `tests/test_repo_rules.py` keeps the copies aligned.
  Each engine's `test_caller_auth.py` enforces the bind and token cases.

## Consequences

- Good: widening `ECHO_BIND` without a token no longer leaves synthesis and STT open.
- Bad: a deployment that widens `ECHO_BIND` must set `ECHO_API_TOKEN` and give it to every caller, including
  the Wyoming bridges.
- Gap: `GET /clones` stays a read, so clone ids and owners remain listable by whoever reaches the port.

## When to revisit

If cortex grows a named-consumer check that can share `Authorization` with `ECHO_CLONE_TOKENS`, or if a
per-user login (cortex ADR-0015) scopes `GET /clones`.

## Sources

- smk762/argus-echo#7.
- argus-cortex ADR-0012 (service token off loopback) and `argus_cortex.auth.check_bearer`.
- docs/api.md "Security"; compose.yaml `ECHO_BIND`.
