# Architecture decision records

argus-echo's own decisions, one per file, in the MADR format that
[cortex ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Suite-wide decisions live in [argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr);
echo's records build on these:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP. Echo's engines import cortex's admin auth, upload caps
  and `ResidentHealth`, and clients reach them only over HTTP.
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract. Every local engine is an iris resident.
- [cortex ADR-0005](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0005-dev-is-the-default-branch-main-only-takes-releases.md):
  `dev` is the default branch; `main` only takes releases.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

Records 0001 to 0007 were backfilled by an agent from `CLAUDE.md`, `INVARIANTS.md`, issues and merged PRs (#75). Each
is **proposed** until a person reads it against its sources and accepts it; accepting one changes its `status` here
and in its front matter. Later records are written with the change that makes the decision.

**Proposed** says nobody has signed the record off, not that its decision is waiting: `dev` already works as the
proposed records below say. So 0008 is superseded although 0011 is still proposed. The engine follows 0011, which keeps
0008's token requirement on Grok's synthesis and changes only the development opt-out.

The date is the day the decision was made. The number only names the record, so read the order of decisions from the
dates: 0013 is a day older than 0012, because both reached `dev` as 0012 and the older one was renumbered.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-each-engine-is-its-own-server-environment-and-image.md) | Each engine is its own server, Python environment and image; engines never import `argus_echo` | proposed | 2026-11-17 |
| [0002](0002-one-s3-bucket-per-engine.md) | Give every engine its own S3 bucket | proposed | 2026-11-17 |
| [0003](0003-one-http-contract-per-capability.md) | One HTTP contract per capability, advertised in `/health` `capabilities` | proposed | 2026-11-20 |
| [0004](0004-clone-archives-carry-safetensors-never-a-pickle.md) | Clone archives carry `prompt.safetensors`; an uploaded pickle is refused unread | proposed | 2026-11-22 |
| [0005](0005-pin-every-image-install-to-exact-versions.md) | Pin every XTTS, Qwen and Miso image install to exact versions | proposed | 2026-11-22 |
| [0006](0006-xtts-v2-is-the-suites-cloning-engine.md) | XTTS-v2 is the suite's voice-cloning engine | proposed | 2026-11-22 |
| [0007](0007-grok-is-a-hosted-engine-behind-the-tts-contract.md) | Grok Voice is a hosted engine behind the `tts` contract: no GPU, iris resident or `/admin/*` | proposed | 2026-11-29 |
| [0008](0008-groks-synthesis-needs-a-named-consumers-token.md) | Grok's synthesis needs a named consumer's token; `/admin/*` takes cortex's gate | superseded by [0011](0011-groks-synthesis-has-its-own-development-opt-out.md) | 2026-12-14 |
| [0009](0009-keep-groks-daily-budget-across-a-restart.md) | Keep Grok's daily character budget across a restart | accepted | 2026-12-15 |
| [0010](0010-open-clone-routes-with-echo-clone-insecure-only-on-loopback.md) | Open clone routes with `ECHO_CLONE_INSECURE` only on a loopback bind | accepted | 2026-12-15 |
| [0011](0011-groks-synthesis-has-its-own-development-opt-out.md) | Grok's synthesis has its own development opt-out, `GROK_SYNTHESIS_INSECURE` | proposed | 2026-12-17 |
| [0012](0012-stored-clones-are-safetensors-and-no-server-unpickles.md) | Stored clones are `prompt.safetensors`, and no engine server unpickles a clone | proposed | 2026-12-24 |
| [0013](0013-optional-caller-bearer-required-off-loopback.md) | An optional caller bearer, required when the bind is not loopback | proposed | 2026-12-23 |
| [0014](0014-wyoming-bridges-publish-on-wyoming-bind.md) | Publish Wyoming bridges on `WYOMING_BIND`, and do not inherit the operator bearer in compose | proposed | 2026-12-25 |

`0000-template.md` is cortex's template, not a decision; its link to ADR-0001 points at cortex's record.
