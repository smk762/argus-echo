---
status: proposed
date: 2026-11-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, packaging, ci]
---

# 0001. Each engine is its own server, Python environment and image; engines never import `argus_echo`

## Context and problem

Echo began by salvaging the suite's speech servers into one repo: Miso from smk762/voluptas and XTTS-v2, Qwen3-TTS and
the Wyoming bridge from smk762/agent-composer's `voice-stack/` (`4cae4c0`). Their dependency stacks don't agree: Miso is
locked by its own `uv.lock` on its own torch (`4cae4c0`; torch 2.9.1 after #21), while XTTS and Qwen install torch
2.6.0 from the cu124 index (#45). One Python environment can't hold them all.

Echo also ships a Python package, `argus_echo`, that states the contracts and checks a running engine (`4cae4c0`).
If an engine imported it, the package's dependencies would have to resolve inside every engine's environment too
(`CLAUDE.md` at `4cae4c0`, "Must never happen": "their environments conflict").

## Decision drivers

- The engines' torch and library versions conflict (`4cae4c0`; #21; #45).
- Each engine needs its own image and GPU budget so it can be placed and evicted on its own (`4cae4c0`: "CI per
  engine; one GHCR image per engine on release"; #9: "its own `engines/<engine>/` environment, image, Compose profile
  and iris resident").

## Considered options

1. **One directory, environment, image, Compose profile and test job per engine, sharing nothing with the package.**
   Chosen (`4cae4c0`).
2. Not recorded: the sources record no other option.

## Decision

- Each engine lives in `engines/<engine>/` with its own server, dependency files and `Dockerfile` (`4cae4c0`).
- Release builds one image per engine, `ghcr.io/smk762/argus-echo-<engine>` (`4cae4c0`; `CLAUDE.md` "CI / release").
- CI's `engines.yml` runs each engine's tests in its own environment, from that engine's `requirements-test.txt` (#11).
- No file under `engines/` imports `argus_echo`. `tests/test_repo_rules.py::test_no_engine_imports_argus_echo` enforces
  it with an AST scan of both import forms (#15). What engines share comes from argus-cortex instead (cortex ADR-0002).
- A new engine follows `docs/new-engine.md`, copied from `engines/whisper/` (#15).

## Consequences

- Good: an engine's dependencies can move without touching the others, as Miso's torch 2.9.1 bump did (#21).
- Good: Whisper (#14) and the hosted Grok engine (#68) were added as new directories without changing the existing
  engines.
- Bad: shared code can't live in `argus_echo`; it goes to argus-cortex or is repeated per engine.
- Bad: the engines are linted for errors only and are outside the package's ruff config (`CLAUDE.md` "Conventions &
  gotchas").

## When to revisit

Not recorded.

## Sources

- `4cae4c0` (2026-11-17), "Start argus-echo: Miso, XTTS-v2 and Qwen3-TTS behind one contract", and `CLAUDE.md` as it
  stood there.
- #9, the speech-repo epic.
- #11, each engine's test dependencies in `requirements-test.txt`.
- #14, the Whisper engine; #68, the Grok engine.
- #15, `test_no_engine_imports_argus_echo` and `docs/new-engine.md`.
- #21, Miso's torch 2.9.1; #45, the XTTS and Qwen torch pins.
- `INVARIANTS.md`, the "An engine importing `argus_echo`" row.
