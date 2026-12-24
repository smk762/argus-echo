---
status: superseded
date: 2026-12-23
deciders: [smk762]
supersedes: []
superseded-by: [13]
tags: [engines, security, api]
---

# 0014. Redirect the duplicate caller-bearer record stub to ADR 0013

This file is a redirect. The decision on the optional caller bearer is
[ADR 0013](0013-optional-caller-bearer-required-off-loopback.md). Number 0012 already belongs to
[stored clones are safetensors](0012-stored-clones-are-safetensors-and-no-server-unpickles.md),
so the duplicate this file once was is retired here.

## Context and problem

A second copy of the caller-bearer record was checked in under number 0012 and was empty, so the
ADR lint refused the tree for a missing front matter and two files sharing one number.

## Decision drivers

- One number, one record: ADR numbers are unique across `docs/adr/` (docs/adr/README.md).
- A record nobody lists in the index is a record nobody finds.

## Considered options

1. **Retire the duplicate under the next free number and point at ADR 0013.** Chosen.
2. **Keep two records numbered 0012.** Rejected: a number names exactly one decision.

## Decision

Follow [ADR 0013](0013-optional-caller-bearer-required-off-loopback.md). This file adds no
decision; it only keeps the old path from being read as one.

## Consequences

- Good: every ADR number is used once and the index lists every file.
- Bad: one stub file left in `docs/adr/` until a commit can remove it.

## When to revisit

When the file can be deleted from the tree.

## Sources

- `docs/adr/README.md` "Architecture decision records".
