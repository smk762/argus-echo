---
status: proposed
date: 2026-11-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [storage, s3, cloning]
---

# 0002. Give every engine its own S3 bucket

## Context and problem

Every TTS engine stores its voice clones at the same key, `voice_clones/<id>/prompt.safetensors`, each in its own format
(`4cae4c0`). Where agent-composer ran them, XTTS and Qwen shared one bucket, so one engine could overwrite another's
clone (`4cae4c0`: "a shared bucket (as agent-composer's xtts and tts had) lets one overwrite another").

## Decision drivers

- Clone keys collide across engines and the formats differ, so a clone read by the wrong engine is useless
  (`4cae4c0`; `INVARIANTS.md`, "Two engines sharing an S3 bucket").
- Clone archives say which engine made them, and an archive from another engine is refused on import (#20, #42), so
  clones were never meant to move between engines by sharing storage.

## Considered options

1. **One bucket per engine.** Chosen (`4cae4c0`).
2. **One shared bucket, as agent-composer had.** Rejected: keys collide and one engine overwrites another (`4cae4c0`).

A shared bucket with a per-engine key prefix is not recorded as considered.

## Decision

- `compose.yaml` gives each engine its own `S3_BUCKET_NAME`, from its own variable with its own default:
  `MISO_S3_BUCKET` (`voice-miso`), `XTTS_S3_BUCKET` (`voice-xtts`) and `QWEN_S3_BUCKET` (`voice-qwen`) (`4cae4c0`).
- `tests/test_repo_rules.py::test_no_two_engines_share_an_s3_bucket` fails if two services share a default or a
  variable (#15).
- An engine that would start with an S3 configuration it can't use is refused at startup (#23 for XTTS and Qwen;
  #80, fixed in #83, for Miso).

## Consequences

- Good: no engine can overwrite another's clone.
- Bad: moving to another engine means re-cloning from the source clips, not copying the store (#51: "Clone stores are
  engine-specific ... re-cloning from the source clips rather than converting").
- Bad: one more bucket to provision per engine that stores clones.

## When to revisit

Not recorded.

## Sources

- `4cae4c0` (2026-11-17), the per-engine buckets in `compose.yaml` and the reason in its commit message.
- #15, `test_no_two_engines_share_an_s3_bucket`.
- #20, #42, clone archives that name their engine.
- #23, an unusable S3 endpoint refused at startup (XTTS, Qwen); #80 and #83, the same for Miso.
- #51, engine-specific clone stores.
- `INVARIANTS.md`, the "Two engines sharing an S3 bucket" row.
