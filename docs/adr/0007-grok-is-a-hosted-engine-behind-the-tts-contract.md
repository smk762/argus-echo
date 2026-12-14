---
status: proposed
date: 2026-11-29
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [engines, hosted, security, api]
---

# 0007. Grok Voice is a hosted engine behind the `tts` contract: no GPU, iris resident or `/admin/*`

## Context and problem

argus-mask asked for Grok voices (#67). Mask already consumes TTS as a peer, over `POST /synthesise/stream` or
Wyoming. A Grok client inside mask would lock the voices to the talking-face app and leave the suite's other speech
consumers out (#67).

xAI renders the speech, so the engine has no model to load: none of the GPU machinery the local engines carry (iris
leases, demotion, `/admin/*` evict and wake) has anything to act on (#67).

## Decision drivers

- Every TTS consumer should reach Grok the same way it reaches the other engines: by URL, over the existing contract
  (#67).
- The engine must not fake a GPU load (#67: "do not fake a GPU load").
- The official auth path is an API key; Grok OAuth tokens often get `403` on TTS, and echo must not impersonate another
  app's OAuth client (#67).
- The key is a secret that costs money per character (#67, #68).

## Considered options

1. **A new engine in `engines/grok/` that relays the `tts` contract to xAI's `/v1/tts`.** Chosen (#67, #68).
2. **A Grok client in argus-mask.** Rejected: it would serve only mask (#67).
3. **A 0 MiB or no-GPU iris resident.** Left open in #67 ("decide against current iris rules"); #68 registers no
   resident.
4. **Grok OAuth or social login.** Out of scope until xAI documents a first-party OAuth client for API TTS (#67, #68).

## Decision

- `engines/grok/` maps the `tts` routes onto xAI: synthesis to `/v1/tts`, `/speakers` to xAI's built-in voices,
  `/clones` and `/clone-voice` to xAI's custom voices, with a `403` when the plan can't create voices by API (#68).
- `/health` is `ResidentHealth` plus `ServiceHealth` with `capabilities: ["tts"]`; `model_state` is `cpu` when the key
  is set, and degraded (still 200) when it isn't (#68).
- No iris resident, broker registration or `/admin/*` lifecycle routes;
  `engines/grok/tests/test_grok_server.py::test_the_engine_takes_no_gpu_and_registers_with_no_broker` enforces it
  (#68).
- The key is `XAI_API_KEY`. It is never logged, returned or sent anywhere but `GROK_API_BASE`, and isn't forwarded on
  redirects; `test_the_key_is_never_logged_or_returned` enforces it (#68).
- `GROK_MAX_CHARS` (default 5000) caps what one request can send, and so what it can cost (#68).

## Consequences

- Good: mask and other consumers switch to Grok by pointing their TTS URL at it, with no client code (#67, #68).
- Good: speech on a host with no GPU (#51).
- Bad: Grok voices live at xAI; they can't be downloaded or imported elsewhere, and the source clip leaves the lab
  (#51).
- Bad: per-character cost and a dependency on xAI's availability; xAI's errors map to `502`, `503` or `504` (#68).
- Gap: how visitors should reach the engine is undecided (#68, "Not done here").

## When to revisit

If xAI documents a first-party OAuth client for API TTS (#67). Speech-to-speech over xAI's realtime API would be a
`duplex` engine, not a change to this one (#67).

## Sources

- #67 (2026-11-29), "Grok Voice (xAI) TTS engine behind the existing contract".
- #68, the engine, its tests and the two `INVARIANTS.md` rows it added.
- #51, Grok's place relative to the cloning engine.
