---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, cloning, api]
---

# 0004. Clone archives carry `prompt.safetensors`; an uploaded pickle is refused unread

This record is **proposed**: a person has not accepted it yet (`docs/adr/README.md`). The Decision below describes
the import path that shipped on Miso, XTTS and Qwen. Stored clones are covered by
[ADR 0012](0012-stored-clones-are-safetensors-and-no-server-unpickles.md), which is also **proposed**.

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
  XTTS and Qwen), validates them, and writes the stored clone as `voice_clones/<id>/prompt.safetensors` from the
  validated tensors ([ADR 0012](0012-stored-clones-are-safetensors-and-no-server-unpickles.md); originally `torch.save`
  before ADR 0012). An archive whose metadata names another engine is refused (#20, #42).
- An archive holding only `prompt.pt` gets a `422` saying to re-export it, and the member is never read. If an archive
  carries both, only `prompt.safetensors` is used (#20, #42).
- `POST /clones/import` needs a named consumer's `ARGUS_ECHO_CLONE_TOKENS` bearer on Miso, XTTS and Qwen, like every
  clone route: `401` without one, `503` while none is configured. The one opt-out is `ARGUS_ECHO_CLONE_INSECURE=1` on a
  loopback bind ([ADR 0010](0010-open-clone-routes-with-echo-clone-insecure-only-on-loopback.md)). Refusing pickles
  doesn't replace that check. `tests/test_repo_rules.py::test_every_clone_route_takes_the_clone_token` and each
  engine's `test_clone_auth` hold it. Grok has no import route.
- Stored clones now use the same `voice_clones/<id>/prompt.safetensors` format on Miso, XTTS and Qwen under
  [ADR 0012](0012-stored-clones-are-safetensors-and-no-server-unpickles.md). `voice_clones/<id>/prompt.pt` names two
  things:
  - **The public `voice_clone_id`**, an opaque string every clone keeps. No engine opens a file because a client sent it:
    the engine takes `<id>` from it and reads `voice_clones/<id>/prompt.safetensors`. `<id>` must match
    `^[A-Za-z0-9_-]{1,64}$`, so it can't hold a `/`, a `.` or an encoded separator. Anything else is refused before
    storage is read. `engines/miso/test_clone_id_safety.py`, `engines/xtts/tests/test_clone_owner.py` and Qwen's
    `test_clones.py` hold it.
  - **The stored pickle of a clone made by 0.4 or older**, an object at that same key. When
    `voice_clones/<id>/prompt.safetensors` is missing and this object exists, the engine answers `422` without reading
    it. `migrate_clones.py` looks for exactly these objects and writes `prompt.safetensors` beside each.

  When #20 and #42 first shipped, this record had left stored clones as
  server-written `prompt.pt` pickles converted on download; ADR 0012 superseded that storage layout so no engine server
  writes or reads pickles at all.
- Archive-import enforcement lives in `engines/miso/test_clone_pipeline.py::CloneArchiveSafetyTest` (#20),
  `engines/xtts/tests/test_clone_archive.py` and Qwen's `test_clones.py` (#42): although XTTS and Qwen stub `torch` in
  lightweight unit runs (XTTS CI also runs real CPU `torch`), both parse imports through real `safetensors.numpy`
  rather than `torch`, and their archive tests patch `torch.load` and `pickle` entry points to raise `AssertionError`
  while verifying a legacy `prompt.pt` archive member is refused unread on `/clones/import`. Under the combined
  ADR 0004 + ADR 0012 safetensors storage design, `tests/test_repo_rules.py::test_no_engine_server_can_unpickle_a_stored_clone`
  AST-checks all three servers to forbid `torch.load`, `torch.save` and `pickle` across both archive and stored-clone
  paths; ADR 0012 names the runtime tests for stored clones.

## Consequences

- Good: no import path runs a pickle from an upload on any engine.
- Bad: archives exported before these changes no longer import; they must be downloaded again from a current engine
  (#20, #42).
- Bad: this record doesn't undo an earlier import. XTTS and Qwen 0.1 and 0.2 loaded the uploaded pickle (Miso's first
  release already refused one), so a hostile archive could run code at import time. An engine that imported an untrusted
  archive needs its host rebuilt and its credentials replaced; converting its clones doesn't undo that.
- Bad: every clone stored before ADR 0012 is itself a pickle, `prompt.pt`, that the server wrote with `torch.save` from
  the validated tensors, not the uploaded bytes. Those files are a residual risk: anyone who could write to the storage,
  code run by a hostile import included, could have replaced one. The servers no longer read them, but ADR 0012's
  `migrate_clones.py` unpickles each to convert it. It refuses to without `--storage-is-trusted`, and its `--dry-run`
  opens none. If someone else could have written there, delete the clones and make them again instead of migrating.

## When to revisit

Not recorded.

## Sources

- #20 (2026-11-22), Miso's safetensors archive and the CVE-2025-32434 analysis.
- #42 (2026-11-22), the same for XTTS and Qwen, closing the security item in #6.
- #6, TTS contract gaps (the XTTS/Qwen import follow-up).
