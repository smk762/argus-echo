---
status: proposed
date: 2026-12-24
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, cloning, storage]
---

# 0012. Stored clones are `prompt.safetensors`, and no engine server unpickles a clone

## Context and problem

ADR 0004 stopped uploads reaching an unpickler, because `torch.load(weights_only=True)` has known bypasses
(CVE-2025-32434, GHSA-63cw-57p8-fm3p) on the torch these images pin. It left stored clones as they were: a pickled
`voice_clones/<id>/prompt.pt`, loaded with that same call on every synthesis and download. Anyone who could write to
an engine's bucket or data directory could therefore run code in the engine.

## Decision drivers

- The loader ADR 0004 rejected for uploads was still on the synthesis path.
- Clients keep a clone's `voice_clone_id`, which is the stored key `voice_clones/<id>/prompt.pt`, so it can't change.
- Upgrading torch isn't open to these engines (ADR 0004, ADR 0005).

## Considered options

1. **Store safetensors, and convert old clones with a separate command an operator runs once.** Chosen.
2. **Convert each pickle when it is first read, or all of them at startup.** Rejected: the server would keep the
   unpickler, reachable from a storage file, for as long as it kept the conversion.
3. **Refuse a pickle the server can't show it wrote (a signature).** Rejected: existing clones carry none, and it adds a
   key to manage.
4. **Leave it and rely on storage being private.** Rejected by the owner, 2026-12-24.

## Decision

- Miso, XTTS and Qwen store a clone's prompt as `voice_clones/<id>/prompt.safetensors`, in the format and with the
  checks of the clone archive (ADR 0004). `voice_clones/<id>/prompt.pt` stays the `voice_clone_id`, as a name only.
- No engine server contains `torch.load`, `torch.save` or `pickle`
  (`tests/test_repo_rules.py::test_no_engine_server_can_unpickle_a_stored_clone`). A clone that is still a pickle answers
  `422` naming the migration, and is never read (`test_a_stored_pickle_is_never_read` in each engine's tests). It still
  holds its id, is listed, and can be deleted by its owner.
- Each engine's image carries `migrate_clones.py`, which converts the pickles with the engine stopped
  ([voice-cloning.md](../voice-cloning.md#migrate-stored-clones)). It is the only code that unpickles a clone. It
  deletes a pickle only after its replacement has been written and read back.
- Storage that anyone but the engine could have written to is not migrated: its clones are deleted and made again.
  `migrate_clones.py` can't tell, so it refuses to convert until the operator passes `--storage-is-trusted`. `--dry-run`
  opens no pickle, so it needs no flag (`test_a_dry_run_never_opens_a_pickle` and
  `test_a_real_run_needs_the_storage_to_be_called_trusted` in each engine's migration tests).

## Consequences

- Good: write access to clone storage no longer runs code in an engine. What is left of GHSA-63cw-57p8-fm3p is model
  checkpoints (ADR 0005).
- Good: a clone is validated the same way whether it was uploaded or stored.
- Bad: an upgrade needs one manual step per engine, and until it runs old clones answer `422`.
- Bad: an older version can't read converted clones; `--keep` leaves the pickles for a rollback.
- Bad: the migration itself unpickles, with `weights_only=True`, on the operator's word that the storage is trusted.
- Bad: a dry run can't say whether a clone will convert.

## When to revisit

Remove `migrate_clones.py` once no deployment still has a `prompt.pt` in storage.

## Sources

- ADR 0004 and ADR 0005; #20 and #42, the archive change.
- The owner's decision of 2026-12-24 on audit packs 76520a913f, 6b8b8993f9, c2c60bf48c and d0b3c90d1b.
