---
status: proposed
date: 2026-11-20
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [api, contract, engines]
---

# 0003. One HTTP contract per capability, advertised in `/health` `capabilities`

## Context and problem

Echo started with one contract, TTS, and assumed every engine served it: `argus-echo check` called `/speakers` and
`/synthesise/stream` unconditionally (#2). The plan to make echo the suite's single home for speech brought engines
that can't serve that contract: speech to text, and a full-duplex dialogue model, Haru-4B, which "cannot serve the
existing TTS contract" (#9).

Without a way for an engine to say what it serves, a client or `check` would send TTS requests to an STT engine (#2).

## Decision drivers

- New kinds of engine (STT, duplex) belong in echo rather than in new repos (#9).
- `check` must not send TTS requests to an engine that doesn't serve TTS (#2, "Done when").
- The change had to land on the TTS engines alone first, with no behaviour change (#2).

## Considered options

1. **One contract per capability (`tts`, `stt`, later `duplex`), each engine naming its capabilities in `/health`.**
   Chosen (#2, #9; carried out in #14 and #15).
2. **A separate `GET /capabilities` route.** Offered as an alternative in #2; `/health` was used instead (#14, #15).
3. **A new repo per kind of engine.** Rejected in #9 ("rather than starting new repos for each").

## Decision

- `src/argus_echo/contract/` holds one module per capability (`tts.py`, `stt.py`); `from argus_echo.contract import
  SynthesiseRequest` still works (#14).
- Every engine's `/health` carries `capabilities`: `["tts"]` on Miso, XTTS, Qwen (#15) and Grok (#68), `["stt"]` on
  Whisper (#14). Each engine's `test_health` validates it (#15; `INVARIANTS.md`).
- `argus-echo check` runs only the suites `capabilities` names. An engine that names none is treated as `tts`, a
  fallback kept for third-party engines (#14, #15).
  `tests/test_stt.py::test_an_stt_engine_gets_no_tts_checks_and_a_read_only_check_loads_nothing` enforces that an
  STT-only engine gets no TTS checks (#14).
- A change to a contract changes every engine of that capability, and `docs/api.md` says which engines differ
  (`CLAUDE.md` "Conventions & gotchas", from #15).

## Consequences

- Good: Whisper (#14) and Grok (#68) joined without changing how clients reach the TTS engines; clients switch engine by
  URL (#67).
- Good: `check` can run against any engine without loading a model it shouldn't.
- Bad: every engine of a capability must change together when its contract changes.
- Gap: the `duplex` contract doesn't exist yet; it arrives with Haru (#3).

## When to revisit

Not recorded. The `duplex` engine (#3) is the next test of the scheme.

## Sources

- #2 (2026-11-20), "Per-capability contracts: engines advertise tts / stt / duplex".
- #9, the speech-repo epic, and #3, the Haru-4B duplex engine.
- #14, the contract package, Whisper with `["stt"]` and the capability-aware `check`.
- #15, the TTS engines' `["tts"]`, their `test_health`, and the per-capability wording in `CLAUDE.md`.
- #67, #68, the Grok engine.
- `INVARIANTS.md`, the `/health` and "`check` sending TTS requests" rows.
