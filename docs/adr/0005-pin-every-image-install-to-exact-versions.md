---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [build, reproducibility, images]
---

# 0005. Pin every XTTS, Qwen and Miso image install to exact versions

## Context and problem

`/health`'s `image: {version, revision}` didn't pin what shapes the audio, because two builds of one revision could
install different libraries (#32). XTTS and Qwen installed torch, coqui-tts or qwen-tts and the rest unpinned, and
Miso's server extras resolved freely beside its `uv.lock` (#32, #45). argus-proof's reproducibility claim rests on a
fixed stack, so it raised this in its review of #30 (#32).

## Decision drivers

- argus-proof needs a revision to imply its library versions (#32).
- The pins must not change the audio: they start from what the published 0.1.0 images contain, the environment #30's
  reproducibility measurement ran (#45).
- torch's build (CUDA or CPU) must stay selectable through the torch index URL (#45).

## Considered options

1. **An exact-pin constraints file per image, passed as `-c` to every install.** Chosen (#45).
2. **A lock installed with `pip install --require-hashes`.** Offered in #32 as an alternative; #45 used constraints.

## Decision

- XTTS and Qwen: every `pip install` in the `Dockerfile` takes `-c /tmp/constraints.txt`, from
  `engines/{xtts,qwen}/constraints.txt` (#45).
- Miso: `uv pip install` takes `-c server-constraints.txt`, which lists only the packages `uv.lock` doesn't name, so a
  `uv.lock` bump never conflicts with it (#45).
- torch and torchaudio are pinned as `==2.6.0` without a local label, so `XTTS_TORCH_INDEX_URL` / `TTS_TORCH_INDEX_URL`
  still choose the build (#45).
- `tests/test_repo_rules.py::test_every_image_install_is_pinned_to_exact_versions` fails an install without its `-c`
  and any constraints entry that isn't `name==version` (#45).
- `/health` reports the runtime stack as `image.runtime`, so the versions are visible whatever the image (#43).

## Consequences

- Good: a revision implies its whole XTTS, Qwen or Miso stack, which argus-proof's reproducibility check relies on
  (#32, #43).
- Bad: upgrading torch, argus-cortex or coqui-tts is now an explicit edit to these files (#45), including the torch 2.10
  that fixes GHSA-63cw-57p8-fm3p (#45, #6).
- Gap: the rule covers the XTTS, Qwen and Miso images only. Whisper pins its main libraries directly (#32), and the
  Grok, Whisper and Wyoming images aren't under the test.

## When to revisit

Not recorded.

## Sources

- #32 (2026-11-22), "Pin the XTTS and Qwen images' audio stack, and report runtime library versions in /health".
- #45, the constraints files and `test_every_image_install_is_pinned_to_exact_versions`.
- #43, `image.runtime` in `/health`.
- #30, the reproducibility measurement the pins start from.
- `INVARIANTS.md`, the "image install that resolves a package version at build time" row.
