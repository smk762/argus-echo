---
status: accepted
date: 2026-12-15
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, hosted, security]
---

# 0009. Keep Grok's daily character budget across a restart

## Context and problem

ADR 0008 bounds what the Grok engine can bill the operator's xAI team: `GROK_DAILY_CHARS` characters a UTC day, then
`429` until midnight, without calling xAI. That count lived only in the process. A crash, redeploy or restart zeroed
`daily_chars.used` and opened another full allowance the same UTC day. The cap in ADR 0008 did not survive the thing
that happens on every deploy.

## Decision drivers

- Every character sent to xAI is billed; a restart must not mint a second allowance (ADR 0008, #139).
- The count is one total for the engine, shared by every consumer, not a per-consumer budget (ADR 0008).
- A record that cannot be trusted must not look like a new day. Resetting on a corrupt file is the failure this
  closes.

## Considered options

1. **Leave the count in memory.** Rejected: a restart spends the day's budget again.
2. **Store the UTC day's count under `GROK_DATA_DIR`, and refuse synthesis if it cannot be recorded.** Chosen.
3. **A per-consumer budget.** Not this decision. ADR 0008's gap stands (#139).

## Decision

- The characters already sent to xAI on a UTC day are stored under `GROK_DATA_DIR` as
  `daily-chars/<YYYY-MM-DD>.json`, keyed by that date. Synthesis reads the file back before it calls xAI and reloads
  it after a restart, crash or redeploy. Every process that shares the directory shares the total.
- A request is `503` if that count cannot be recorded, and xAI is not called. A record that cannot be read counts as
  already spent, so a corrupt file cannot clear the day. Deleting the day's file, or an empty `GROK_DATA_DIR`, starts
  the day again. `GROK_DAILY_CHARS=0` still removes the limit.
- `engines/grok/grok_server.py` (`_load_spent`, `_write_spent`) carries it out.
  `engines/grok/tests/test_grok_server.py::test_the_daily_budget_survives_a_restart` enforces it, and the
  `INVARIANTS.md` row "more than `GROK_DAILY_CHARS` characters in a UTC day, including after a restart".

## Consequences

- Good: redeploying the engine no longer resets the day's spend.
- Bad: the volume at `GROK_DATA_DIR` has to outlive the process. A fresh directory starts the day again.
- Gap: still one total for the engine, not per consumer (#139). This does not supersede ADR 0008.

## When to revisit

When a consumer needs its own budget (#139), or the count has to survive a host that does not keep `GROK_DATA_DIR`.

## Sources

- ADR 0008, the daily cap and the per-engine gap (#139).
- `engines/grok/grok_server.py`, the daily-budget block; `engines/grok/tests/test_grok_server.py`.
- `docs/grok.md` "The key and login"; `INVARIANTS.md`, the `GROK_DAILY_CHARS` row.
- `CHANGELOG.md` "[Unreleased]".
