---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [cloning, engines, licence]
---

# 0006. XTTS-v2 is the suite's voice-cloning engine

## Context and problem

Three local engines can clone a voice: Miso TTS 8B, XTTS-v2 and Qwen3-TTS (#51). Every consumer that clones
(argus-proof's speech grids, argus-mask's voices) has to pick one, argus-forge has to emit a fine-tune for it, and each
engine keeps its own clone store in its own format. Supporting all three triples that work (#51).

## Decision drivers

- VRAM: Miso peaks around 18 GB and needs an RTX 3090 to itself; XTTS needs about 2 GB; Qwen3-TTS 0.6B peaked at
  5692 MiB on 27 s clones on an 8 GB card (#51).
- Languages: Miso is English only; XTTS speaks 17 and Qwen is multilingual (#51).
- Licence: XTTS-v2's weights are under the Coqui Public Model Licence, which is non-commercial; Qwen3-TTS is
  Apache-2.0; Miso is modified MIT (#51).
- Built-in speakers, measured with `GET /speakers`: XTTS 58, each speaking any of its languages; Qwen CustomVoice 9;
  Miso none, so without a clone every request gets a random voice (#51, decision comment).

## Considered options

1. **XTTS-v2.** Chosen by the user on 2026-11-22, "as the one with the most speakers"; it is also the smallest (#51).
2. **Qwen3-TTS 0.6B.** Apache-2.0, multilingual and forge's preferred fine-tune target, but the most memory of the
   options that fit 8 GB (#51). Kept as the fallback if XTTS's licence ever matters (#51).
3. **Miso.** Best quality, but English only and needs the RTX 3090 alone (#51). Kept as an English-only quality
   option outside the cloning path (#51).
4. **Grok Voice (hosted).** Not a candidate: xAI keeps the voice, it can't be downloaded or moved, and there is no forge
   fine-tune target (#51, #67).

## Decision

- Consumers that clone use echo's XTTS engine and its `voice-xtts` bucket (#51).
- Fine-tunes go through forge's XTTS-v2 emitter (#51).
- Miso and Qwen can still clone; the README, `docs/voice-cloning.md`, `docs/api.md` and `docs/xtts.md` point at XTTS
  for cloning (#52).

## Consequences

- Good: consumers that clone have one clone store to target for the suite, the `voice-xtts` bucket, one fine-tune path,
  and the smallest VRAM cost of the three (#51).
- Good: Miso and Qwen remain supported cloning engines with their own clone stores, so clones made there keep working
  there; this ADR does not migrate or unify them (#51, #52).
- Bad: audio cloned with XTTS-v2, and any XTTS fine-tune, can't be used commercially (#51, #52).
- Bad: a clone held in Miso's or Qwen's store is not moved to XTTS; moving it means re-cloning from the source clips
  (#51).

## When to revisit

If commercial use of cloned audio ever matters, Qwen3-TTS 0.6B (Apache-2.0) is the recorded fallback (#51, #52).

## Sources

- #51 (2026-11-22), "Narrow the suite to one voice-cloning engine (VRAM, licence and language trade-offs)", and its
  decision comment.
- #52, the decision recorded in echo's docs.
- #67, Grok's hosted custom voices.
