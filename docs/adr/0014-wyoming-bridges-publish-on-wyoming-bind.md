---
status: proposed
date: 2026-12-25
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [compose, security, wyoming]
---

# 0014. Publish Wyoming bridges on `WYOMING_BIND`, and do not inherit the operator bearer in compose

## Context and problem

Compose published every port, including the Wyoming bridges, on `ECHO_BIND` (loopback by default). The
bridges have no authentication. Widening `ECHO_BIND` so another machine can reach an engine also exposed
those unauthenticated ports. The TTS bridges defaulted `TTS_TOKEN` to the operator's caller bearer, and
`wyoming-whisper` sent that bearer as `STT_TOKEN`, so anyone who reached a bridge could spend it
(docs/api.md "Security"; compose.yaml).

ADR 0013 requires a caller bearer when the published bind is not loopback. That gate does not cover a
Wyoming client: the bridge is the caller, and Wyoming itself has no token.

## Decision drivers

- Wyoming has no authentication, and a bridge that holds a consumer or caller token lets whoever reaches
  its port speak or transcribe with that token (docs/api.md "Security"; docs/grok.md).
- ADR 0013: widening `ECHO_BIND` must not leave synthesis and STT open. The bridges sat on that same bind.
- Local compose and Home Assistant on the same host must keep working with no extra setup.

## Considered options

1. **Publish Wyoming ports on `WYOMING_BIND` (loopback by default), and give a bridge a token for its engine
   only when one is set for that bridge.** Chosen.
2. **Keep every port on `ECHO_BIND` and rely on `ARGUS_ECHO_API_TOKEN`.** Rejected: the bridges are
   unauthenticated, so a widened engine bind would still expose them.
3. **Add Wyoming authentication.** Rejected for this change: Wyoming has no token of its own, and Home
   Assistant's Wyoming integration does not send one.

## Decision

- Engine ports stay on `ECHO_BIND`. Wyoming ports publish on `WYOMING_BIND`, default `127.0.0.1`.
- Compose does not copy `ARGUS_ECHO_API_TOKEN` into a bridge. A TTS bridge sends `WYOMING_<ENGINE>_TOKEN`
  when set; `wyoming-whisper` sends `WYOMING_WHISPER_TOKEN`. Unset, no bearer is sent. These tokens are for the
  engine the bridge calls. They do not authenticate the bridge's own clients.
- A bridge run by hand, outside compose, is the exception: it may use `ARGUS_ECHO_API_TOKEN`, but only while it listens
  on loopback or a Unix socket.
- A Wyoming port is unauthenticated on any address. The loopback default is its only protection. Setting `WYOMING_BIND`
  to another address is the operator's explicit opt-in to an open port, so restrict who can reach it (a firewall rule
  for the Home Assistant host).
- `INVARIANTS.md` and `tests/test_repo_rules.py` hold engine ports to `ECHO_BIND` and Wyoming ports to
  `WYOMING_BIND`, and refuse a compose bridge environment that names the operator token. `INVARIANTS.md` and
  `engines/wyoming/tests/test_declared.py` hold the hand-run rule.

## Consequences

- Good: widening `ECHO_BIND` no longer publishes the unauthenticated bridges, and a bridge no longer
  spends the operator bearer by default.
- Bad: a deployment that wants a bridge on another machine must set `WYOMING_BIND` and, for an owned
  clone or Grok, give that bridge its own consumer token. Whoever reaches the port can then speak or transcribe with
  that token.
- A hand-run bridge can still read `ARGUS_ECHO_API_TOKEN` from its environment or the suite file. It uses it only
  while it listens on loopback or a Unix socket (`engines/wyoming/tests/test_declared.py`); compose stops the inherit
  altogether.

## When to revisit

If Wyoming gains authentication, or if Home Assistant must reach a bridge without publishing it off
loopback.

## Sources

- smk762/argus-echo#378.
- docs/api.md "Security"; compose.yaml `WYOMING_BIND`; INVARIANTS.md compose-port row.
- ADR 0013 (caller bearer off loopback).
