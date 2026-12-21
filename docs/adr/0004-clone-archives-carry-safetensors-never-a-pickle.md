---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, cloning, api]
---

# 0004. Clone archives carry `prompt.safetensors`; an uploaded pickle is refused unread

## Context and problem

`GET /clones/{id}/download` and `POST /clones/import` move a voice clone between engines of the same kind as a zip. The
archive held a pickled `prompt.pt`, and import passed it to `torch.load(..., weights_only=True)` (#20, #42).

On Miso's torch at the time that is CVE-2025-32434, code execution despite `weights_only=True`, and torch advisories
kept finding bypasses of the weights-only unpickler (#20). XTTS and Qwen install torch 2.6.0 from the cu124 index,
which is affected by GHSA-63cw-57p8-fm3p, fixed only in torch 2.10; Qwen's one-class allowlist doesn't change that
(#42). Miso's import route was also unauthenticated (#20).

## Decision drivers

- Uploaded bytes must never reach an unpickler (#20).
- Upgrading torch isn't a fix: Miso couldn't move past torch 2.9 (#20), and the cu124 index stops at 2.6.0 (#42).
- CI stubs torch on XTTS and Qwen, so the parsing CI exercises should be the real one (#42).

## Considered options

1. **A safetensors archive, with import refusing a pickle unread.** Chosen (#20 for Miso, #42 for XTTS and Qwen).
2. **Keep `torch.load(weights_only=True)`, with an allowlist.** Rejected: the CVEs above bypass it, and an allowlist
   doesn't help (#20, #42).
3. **Upgrade torch.** Rejected: not possible on these engines (#20, #42).

## Decision

- An archive is `prompt.safetensors` plus `meta.json`. Scalar fields go in the safetensors metadata header with the
  engine's name and format (`engine`, `format`, and on Miso `format_version`) (#20, #42).
- Import reads tensors only through safetensors (`safetensors.torch.load` from bytes on Miso, `safetensors.numpy` on
  XTTS and Qwen), validates them, and re-serialises the stored clone from the validated tensors. An archive whose
  metadata names another engine is refused (#20, #42).
- An archive holding only `prompt.pt` gets a `422` saying to re-export it, and the member is never read. If an archive
  carries both, only `prompt.safetensors` is used (#20, #42).
- Storage keeps `voice_clones/<id>/prompt.pt`, written only by the server; download converts it to safetensors (#20,
  #42).
- Enforced by `engines/miso/test_clone_pipeline.py::CloneArchiveSafetyTest` (#20), `engines/xtts/tests/test_clone_archive.py`
  and Qwen's `test_clones.py` (#42), which check that no unpickler is reached. Those cover the upload path
  (`/clones/import`) only.
- The stored `prompt.pt` is still a pickle, read on synthesis and on download. Its tests check a different and
  weaker thing, that the read is `torch.load(weights_only=True)` and that a pickle with a payload is refused
  without running it: `engines/miso/test_clone_id_safety.py::CloneIdSafetyTest::test_load_clone_uses_weights_only`,
  `engines/xtts/tests/test_xtts_server.py::test_load_prompt_refuses_pickle_payload`, and Qwen's `test_clones.py`
  (its stand-in `torch.load` asserts `weights_only`). No test shows a stored pickle is safe against the bypasses
  option 2 was rejected for; see Consequences.

## Consequences

- Good: no import path runs a pickle from an upload on any engine.
- Bad: archives exported before these changes no longer import; they must be downloaded again from a current engine
  (#20, #42).
- Bad: stored clones are still pickles, loaded with `weights_only=True`; only the server writes them (#20). That
  holds for clones imported before this change too: every released import (0.1.0 on) loaded the upload and stored
  `torch.save` of the validated tensors, never the uploaded bytes. A hostile archive could run code at import time
  then, but it left no pickle of its own in storage for a later load to run.

## When to revisit

Not recorded.

## Sources

- #20 (2026-11-22), Miso's safetensors archive and the CVE-2025-32434 analysis.
- #42 (2026-11-22), the same for XTTS and Qwen, closing the security item in #6.
- #6, TTS contract gaps (the XTTS/Qwen import follow-up).
