# Miso engine: HTTP API

Source: [engines/miso/miso_server.py](../engines/miso/miso_server.py). Published on
port 8140 by `compose.yaml` (`MISO_PORT`). The shared contract and how the engines
differ are in [api.md](api.md); this page is Miso's detail. The contract started
as XTTS-v2's, so field names
such as `voice_clone_id`, `companion_id` and `gpt_cond_len` come from XTTS.

Handler errors are JSON: `{"error": "<message>", ...}`. A body that fails request-schema
validation before the handler runs (omitted or `null` `text`, or wrong types) gets FastAPI's standard 422
`{"detail": [...]}` instead; a present string `text` that is empty (`""`) or whitespace-only passes schema
validation and returns `422 {"error": "text is required"}`.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | [`/synthesise`](#post-synthesise) | Text to a stored WAV; returns its URL |
| POST | [`/synthesise/stream`](#post-synthesisestream) | Text to raw PCM, streamed as it is generated |
| POST | [`/analyze-clips`](#post-analyze-clips) | Score candidate reference clips (no clone made) |
| POST | [`/clone-voice`](#post-clone-voice) | Build and store a one-shot voice clone |
| GET | [`/clones`](#get-clones) | List stored clones |
| GET | [`/clones/{companion_id}/download`](#get-clonescompanion_iddownload) | Clone as a zip |
| DELETE | [`/clones/{companion_id}`](#delete-clonescompanion_id) | Delete a clone |
| POST | [`/clones/import`](#post-clonesimport) | Import a downloaded clone zip |
| GET | [`/speakers`](#get-speakers) | Built-in integer speakers |
| GET | [`/health`](#get-health) | Readiness, model state, GPU lock, memory |
| GET | [`/media/{key}`](#get-mediakey) | Serve stored files (local backend only) |
| POST | [`/admin/evict`, `/admin/unload`, `/admin/wake`](#admin) | Move the model between states |

## Status codes shared by the synthesis routes

These apply to `/synthesise` and `/synthesise/stream`. `/admin/wake` can also return the load errors. `/clone-voice` does not load the model; it only returns `503 Model still loading` while another request is loading it:

| Status | Body `error` | Meaning | Retry? |
| --- | --- | --- | --- |
| 422 | `text is required` | Present string `text` is empty (`""`) or whitespace-only (omitted or non-string `text` fails schema validation and returns FastAPI's `{"detail": [...]}`) | No |
| 422 | `Miso supports English only (language 'en'); got '…'` | `language` is not `en` or a region of it (`en-US`, `en_GB`). Body adds `supported_languages: ["en"]`. Checked before the model loads | No |
| 422 | various | Bad `voice_clone_id` (`Voice clone not found: …`), non-integer `speaker`, bad `context`, or reference + text too long for the prompt. (A non-finite `temperature` fails schema validation instead: FastAPI's `{"detail": [...]}` 422) | No |
| 503 | `Model still loading` | Another request is loading the model | Yes |
| 503 | `Model load failed: …` | Loading failed (non-OOM). `/health` shows `model_state: "error"` | After fixing the cause |
| 503 | `GPU OOM while loading the model` / `GPU OOM while generating` | CUDA out of memory. Body adds `detail` and `gpu`. Header `Retry-After: ARGUS_ECHO_MISO_OOM_RETRY_AFTER_S` (30) | Yes, after `Retry-After` |
| 503 | `TTS busy: another generation holds the GPU` | Waited `ARGUS_ECHO_MISO_LOCK_WAIT_S` (120 s) for the single GPU lock. Body `holder` = `{request_id, endpoint, busy_s}`. `Retry-After: 5` | Yes |
| 503 | `Model was unloaded while the request waited; retry` | An admin unload or demote happened mid-request. Body `model_state`. `Retry-After: 1` | Yes |
| 503 | `GPU error` | Non-OOM CUDA runtime error. Body adds `detail`, `gpu` | Usually not; check `/health` |
| 504 | `TTS generation timed out after N s` | `/synthesise` only: generation ran past `ARGUS_ECHO_MISO_GEN_TIMEOUT_PAD_S + ARGUS_ECHO_MISO_GEN_TIMEOUT_FACTOR × audio budget` | Maybe; the GPU lock stays held until the stuck generation returns |
| 500 | `TTS generation failed: …` / `TTS preparation failed: …` | Anything else | — |

Only one generation runs at a time. Requests queue on the GPU lock for up to
`ARGUS_ECHO_MISO_LOCK_WAIT_S` seconds before they get the 503 busy answer.

## POST /synthesise

Generates the whole utterance, stores it as a WAV, and returns its URL.

Request (`application/json`):

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `text` | string | required | English only |
| `voice_clone_id` | string | `null` | A clone's `voice_clone_id` (`voice_clones/<id>/prompt.pt`) or bare `companion_id`. An owned clone speaks only for its owner: send `Authorization: Bearer <token>` with the owner's `ARGUS_ECHO_CLONE_TOKENS` token. Anyone else gets the `422 Voice clone not found` a missing clone gets ([owners](api.md#clone-owners)); a clone with no recorded owner is open to every caller |
| `speaker` | string | `null` | Integer speaker id as a string (`"0"`, `"1"`). Ignored when `voice_clone_id` is set. Default `ARGUS_ECHO_MISO_DEFAULT_SPEAKER` |
| `temperature` | number | `null` | Clamped to 0.1–1.5. Order of precedence: request, then the clone's `meta.json`, then `ARGUS_ECHO_MISO_TEMPERATURE` |
| `topk` | integer | `null` | At least 1 (0 or negative is 422). Above 200 is clamped to 200; the sampler also clamps to the codebook size. Same precedence, falling back to `ARGUS_ECHO_MISO_TOPK` |
| `context` | array | `null` | Previous utterances for continuity, oldest first. See [Context](#context) |
| `seed` | integer | `null` | `0` to `4294967295`. Seeds the sampler before generation (python, numpy, torch CPU and CUDA). Without a clone it also fixes the otherwise random voice. See [api.md](api.md#reproducibility) |
| `language` | string | `"en"` | `en`, or a region of it (`en-US`, `en_GB`). Anything else is `422`: Miso speaks English only |
| `speed` | number | `null` | Speaking rate, `0.7` to `1.5` (clamped; unset, not positive or not finite is `1.0`). The audio is time-stretched after synthesis with the pitch kept (WSOLA), before the edge fades; a stream is stretched chunk by chunk, which gives the same samples as stretching the whole clip, but it is a separate sampling run, so its concatenation is not the same as `/synthesise`'s audio. `1.0` leaves it untouched |
| `voice_description`, `instruction`, `emotion` | — | — | Accepted for XTTS compatibility and ignored |

Response `200`:

```json
{
  "audio_url": "http://host:8140/media/generated/voice/<uuid>.wav",
  "duration": 2.48,
  "duration_seconds": 2.48,
  "format": "wav",
  "seed": null,
  "engine": "miso",
  "model": "MisoLabs/MisoTTS",
  "clone": null,
  "renderer": "local"
}
```

The audio is 24 kHz mono, faded in by `ARGUS_ECHO_MISO_FADE_IN_MS` and out by
`ARGUS_ECHO_MISO_FADE_OUT_MS`. Its length is capped by the
[length budget](miso-config.md#length-budget).
It carries Miso's imperceptible AI-generated-audio watermark, which
`generator.generate()` applies to the whole clip.

## POST /synthesise/stream

Same request body as `/synthesise`. The response body is raw audio, sent as
the model produces it, so the first bytes arrive after roughly
`ARGUS_ECHO_MISO_STREAM_FIRST_FRAMES` frames (80 ms of audio each) have been generated, rather than after the whole clip.

Response `200`, `Content-Type: application/octet-stream`, headers:

| Header | Value |
| --- | --- |
| `X-Sample-Rate` | `24000` |
| `X-Audio-Format` | `pcm_f32le` |
| `X-Channels` | `1` |
| `X-Echo-Watermark` | `none`: the stream is not watermarked, unlike `/synthesise` |
| `Cache-Control` | `no-store` |
| `X-Echo-Engine` | `miso` |
| `X-Echo-Model` | `ARGUS_ECHO_MISO_MODEL` |
| `X-Echo-Clone` | The `voice_clone_id` that spoke it, percent-encoded; empty when none was used |
| `X-Echo-Renderer` | `local` |

**Format:** little-endian IEEE float32 samples, mono, 24 kHz, no header. Every 4
bytes is one sample in [-1, 1]. Chunks can be any multiple of 4 bytes; join
them in order. The joined stream gets the same edge fades and length budget as
`/synthesise`, but it is a separate sampling run (so not the same audio), and
streamed audio is **not watermarked**: the
watermark needs the whole clip, which would cost the low first-byte latency.
That is a deliberate exception, and `X-Echo-Watermark: none` states it on each
response so a client can label the audio.
(The server holds back the last `ARGUS_ECHO_MISO_FADE_OUT_MS` of each chunk until it knows
whether more follows, so the fades match.)

Error behaviour:

- Validation, load, OOM and busy errors are reported **before** streaming
  starts, as a normal JSON error with the status codes above.
- Once the 200 has been sent there is no status left to report an error with. If generation
  fails, passes its deadline, or produces nothing for `ARGUS_ECHO_MISO_STREAM_CHUNK_TIMEOUT_S`,
  the server aborts the response: the connection closes without the chunked body's
  terminating chunk, so an HTTP client reports an incomplete read (httpx raises
  `RemoteProtocolError`, `curl` exits 18). A stream that ends cleanly is a complete
  utterance; treat an incomplete one as failed and don't keep or replay its audio. The
  server logs the reason.
- A client that stops reading for `ARGUS_ECHO_MISO_STREAM_STALL_S` is dropped and the GPU
  is released.

To play it in a browser, read the body into a `Float32Array` and queue it into
an `AudioBuffer` at 24000 Hz.

## Context

`context` lets a client pass back the previous utterance(s) so the next one
continues in the same voice and prosody:

```json
{
  "text": "And that is why I came back.",
  "voice_clone_id": "alice",
  "context": [
    {"text": "I left the city in March.", "audio": "<base64 of the bytes /synthesise/stream returned>"}
  ]
}
```

- `audio` is base64 of **pcm_f32le, 24 kHz mono** (exactly the stream format
  above). WAV files are not accepted here.
- At most `ARGUS_ECHO_MISO_CONTEXT_MAX_SEGMENTS` (2) segments and `ARGUS_ECHO_MISO_CONTEXT_MAX_SECONDS`
  (20) of audio in total. Over either limit is a 422.
- Each segment needs non-empty `text`. Audio that is not valid base64, is not a
  multiple of 4 bytes, holds NaN or infinite samples, or has any sample beyond ±4 (far outside
  [-1, 1], which means the wrong format, such as s16 bytes) is a 422.
- Segments go after the clone's reference audio. If the prompt would be too
  long, the oldest context segments are dropped first.

## POST /analyze-clips

Scores candidate reference clips so a UI can suggest which to use. Nothing is stored.

Request: `multipart/form-data` with one or more `audio` file parts (any format `torchaudio`/ffmpeg can read).

Response `200`:

```json
{
  "clips": [
    {
      "name": "clip1.wav", "score": 82, "rank": 0, "recommended": true,
      "flags": [], "consistency": null,
      "raw_seconds": 7.1, "speech_seconds": 6.4, "peak": 0.91,
      "clip_ratio": 0.0, "snr_db": 31.2, "noise_floor_dbfs": -58.3
    }
  ],
  "order": [0],
  "threshold": 60,
  "gpt_cond_len": 20,
  "engine": "miso"
}
```

- `score` (0–100) mixes SNR, usable speech length and clipping.
  `recommended` is `score >= ARGUS_ECHO_MISO_ANALYZE_THRESHOLD`.
- `flags` can include `clipping`, `noisy`, `very_short`, `vad_no_speech`,
  `vad_failed:…`, `unreadable:…`.
- `speech_seconds` is `0` with `vad_no_speech`. With `vad_failed:…` it is
  unknown and is `null`.
- `order` lists clip indexes best first; `rank` is each clip's position in it.
- `consistency` is always `null`: Miso has no speaker embedding to compare clips with.
- `gpt_cond_len` is `ARGUS_ECHO_MISO_REF_MAX_SECONDS`, kept under the XTTS key name.

Status: `422` when no `audio` parts are sent, or more than `ARGUS_ECHO_MISO_MAX_CLIPS` (10).
`413` when a clip is over `ARGUS_ECHO_MISO_MAX_CLIP_MB` (50 MB), or the whole body is over
`ARGUS_ECHO_MISO_MAX_CLIPS` × `ARGUS_ECHO_MISO_MAX_CLIP_MB` + 1 MB; the body check runs before anything is
written to disk.

## POST /clone-voice

Creates a one-shot clone. Miso does not train on the clips; it keeps cleaned-up
reference audio plus its transcript and conditions every generation on it.

Request: `multipart/form-data`:

| Field | Required | Notes |
| --- | --- | --- |
| `audio` | yes, one or more | Reference clips. Each is converted to mono 24 kHz, high-passed, VAD-trimmed (when `ARGUS_ECHO_MISO_PREPROCESS=1`) and loudness-normalised, then all are joined and capped at `ARGUS_ECHO_MISO_REF_MAX_SECONDS` |
| `companion_id` | yes | Storage id, stored as `voice_clones/<companion_id>/`. Must match `^[A-Za-z0-9_-]{1,64}$` (no `/`, `.` or `..`; surrounding whitespace is trimmed), else `422`, so it can't leave `voice_clones/`; cloning the same id again replaces the clone but keeps any `temperature`/`topk` in its `meta.json`. Another consumer's clone is not replaced: `404` ([owners](api.md#clone-owners)) |
| `reference_text` | no | Transcript of the reference audio. Strongly recommended. If empty and `ARGUS_ECHO_MISO_STT_URL` is set, each stored clip (trimmed, and cut at the cap) is sent to that engine's `POST /transcribe` and the texts are joined in clip order. A clip the cap cuts to under 0.5 s is not transcribed. A `reference_text` that no longer matches what is stored (a clip failed preprocessing, or the cap cut the reference) is replaced the same way, with the reason in `reference_text_discarded`; without `ARGUS_ECHO_MISO_STT_URL` that is a `422` |
| `voice_name` | no | Display name; defaults to `companion_id` |
| `language` | no | Language of the clips, passed to the STT engine (region dropped: `en-US` → `en`). Default `en` |
| `consent_id` | no | Consent record id mask recorded. Stored in `meta.json`. Required when `ARGUS_ECHO_REQUIRE_CONSENT=1` ([api.md](api.md#security)) |

Response `200`: the clone's metadata, plus `duration` and a per-clip
preprocessing report:

```json
{
  "voice_clone_id": "voice_clones/alice/prompt.pt",
  "companion_id": "alice",
  "name": "Alice",
  "num_clips": 2,
  "total_seconds": 11.3,
  "has_transcript": true,
  "reference_text_source": "stt",
  "reference_text_stt": {"language": "en"},
  "engine": "miso",
  "created_at": 1763000000.0,
  "duration": 11.3,
  "clips": [{"name": "a.wav", "original_seconds": 6.2, "applied": ["mono+24k", "highpass85", "vad_trim", "lufs_norm"], "warnings": []}]
}
```

`reference_text_source` is `"request"` (the caller sent `reference_text`), `"stt"`
(machine-made by the `ARGUS_ECHO_MISO_STT_URL` engine) or `null` (no transcript). With `"stt"`,
`reference_text_stt` records the language asked for, plus the STT `engine` and `model`
when its answer names them. `num_clips` counts the clips in the clone: not one that
failed preprocessing, nor one that starts past `ARGUS_ECHO_MISO_REF_MAX_SECONDS`.

Status: `422` with no clips, more than `ARGUS_ECHO_MISO_MAX_CLIPS` (10), no usable audio after
preprocessing, under 2 s of speech (6 s or more is recommended), or a
`reference_text` that no longer matches the stored audio when `ARGUS_ECHO_MISO_STT_URL` is
unset; `404` (`Voice clone not found: <companion_id>`) when another consumer owns `companion_id`: deliberately the
answer a missing clone gets on the other clone routes, and never `403`. Nothing is stored and the owner stays
([owners](api.md#clone-owners)). A `companion_id` with no clone is created, so on this route `404` always means
another owner: use a different id; `503` (`Model still loading`) only while another request is loading the model (`/clone-voice` does not load the model itself). When the transcript comes from `ARGUS_ECHO_MISO_STT_URL` and that fails, the
clone is refused and nothing is stored: `503` (STT busy, loading or unreachable;
`Retry-After` passed on, else 5), `504` (no answer within `ARGUS_ECHO_MISO_STT_TIMEOUT_S` for a
clip) or `502` (any other STT error, an answer without `text`, or an empty transcript
for every clip). Send `reference_text` to clone without the STT engine. `413` when a clip is over `ARGUS_ECHO_MISO_MAX_CLIP_MB` (50 MB), or the whole body is over
`ARGUS_ECHO_MISO_MAX_CLIPS` × `ARGUS_ECHO_MISO_MAX_CLIP_MB` + 1 MB; the body check runs before anything is
written to disk.

Stored layout, the same as the XTTS engine:

```
voice_clones/<companion_id>/prompt.safetensors   # as in the clone archive, below
voice_clones/<companion_id>/meta.json            # the metadata above
```

The stored prompt is the archive's `prompt.safetensors`, read back on synthesis and
download with the same parser and checks as an import, so the engine never unpickles
a clone. The `voice_clone_id` is still `voice_clones/<companion_id>/prompt.pt`: treat
it as an opaque handle, not a storage path. The stored file is `prompt.safetensors`. A
file at the `prompt.pt` path is a pickle an older version stored: the engine doesn't read it,
and synthesis or download with that clone is a `422` until
[the migration](voice-cloning.md#migrate-stored-clones) has converted it.

To pin sampling for a voice, add `"temperature"` and/or `"topk"` to its
`meta.json`. Request fields still take precedence; invalid values are ignored.

## GET /clones

Response `200`: `{"clones": [<meta.json>, ...]}`, newest first, without any `ref_text` or `reference_text` field
(the route takes no token; see [Admin](#admin)). `500` if storage can't be listed.

## GET /clones/{companion_id}/download

Requires `Authorization: Bearer` with a named consumer's token from `ARGUS_ECHO_CLONE_TOKENS` (`401` without one,
`503` while none is configured; see [Admin](#admin) for the one opt-out). Only a clone's recorded owner may download it ([owners](api.md#clone-owners)).

Response `200`: `application/zip` named `<companion_id>.zip`, holding
`prompt.safetensors` and, if present, `meta.json`. `404` if the clone does not exist or is owned by another
consumer. `422` for a clone an older version stored that hasn't been
[migrated](voice-cloning.md#migrate-stored-clones).

The clone archive format:

| Member | Contents |
| --- | --- |
| `prompt.safetensors` | Tensors: `ref_audio` (float32, 1-D, at `sample_rate`). The safetensors `__metadata__` header holds the scalar fields as strings: `speaker` (integer), `sample_rate` (positive integer), `ref_text` (the transcript), plus `engine` (`miso`), `format` (`miso-clone`) and `format_version` (`1`) |
| `meta.json` | The clone's metadata (`name`, `companion_id`, `temperature`, `topk`, ...), as listed by `/clones` |

Archives made before this format held `prompt.pt` (a torch pickle) and can no
longer be imported; see below.

## DELETE /clones/{companion_id}

`companion_id` can be the stored id, a `voice_clones/<id>` or
`voice_clones/<id>/prompt.pt` key, or the clone's display name (matched
case-insensitively, and also as a slug). Pass the exact stored id when you want
unambiguous deletion: if more than one clone matches (for example, two clones
with the same display name, or a display name colliding with another clone's
stored id), the request is treated as ambiguous and deletes nothing (`404`).
Whatever matches must resolve to one stored id matching `^[A-Za-z0-9_-]{1,64}$`;
a key with any other path, an empty segment or `..` matches nothing (`404`).
Ownership is checked on that resolved stored id under its per-clone write lock
(`404` when another consumer owns it, [owners](api.md#clone-owners)), and only
that clone's `voice_clones/<id>/` objects are deleted.

Response `200`: `{"status": "deleted", "companion_id": "<as given>"}`. `404` if nothing matched, the match was ambiguous, or another consumer owns the resolved clone.

## POST /clones/import

Imports a zip made by `/clones/{id}/download`.

Request: `multipart/form-data`:

| Field | Required | Notes |
| --- | --- | --- |
| `archive` | yes | The zip. Must contain a `prompt.safetensors` (up to 64 MB) with a `ref_audio` tensor; `meta.json` (up to 1 MB) is optional, but must name a valid `consent_id` while `ARGUS_ECHO_REQUIRE_CONSENT=1` (`422`) |
| `companion_id` | no | Id to store under. Default: the archive's `companion_id`, then `voice_name`, then its name. Always slugified |
| `voice_name` | no | Display name override |
| `replace` | no | `true` overwrites a clone already stored under the target id, unless another consumer owns it (`404`, [owners](api.md#clone-owners)). A clone with no recorded owner can be replaced by any consumer, on purpose. Either way the caller is recorded as the owner. Default `false` |

`prompt.safetensors` is parsed with `safetensors.torch.load`, which reads a JSON
header and raw tensor bytes, so an archive cannot run code. Nothing uploaded is
ever unpickled: an archive that holds only a legacy `prompt.pt` is refused
without being read (`torch.load(weights_only=True)` is CVE-2025-32434 on Miso's
torch 2.4, and later torch releases keep finding unpickler bypasses). Re-export
such a clone from an engine running this version, whose download produces
`prompt.safetensors`. A missing `ref_text` in the metadata falls back to
`meta.json`'s `ref_text`; a missing `speaker` or `sample_rate` takes the engine
default.

Response `200`: the new metadata (with `"imported": true`) plus `duration`.
`413` if the uploaded archive is over `ARGUS_ECHO_MISO_MAX_ARCHIVE_MB` (64 MB by default), or the HTTP request
body is over that + 1 MB (refused at the upload boundary before it is written to disk). `409` if the
target id already has a clone and `replace` is not `true`; `404` if another
consumer owns it, whatever `replace` says. `422`
for a bad zip, a missing or malformed `prompt.safetensors` (including a
non-integer `speaker`, a non-positive or non-integer `sample_rate`, non-string
metadata, a missing or empty `ref_audio`, or metadata or `meta.json` that names
another engine), an archive with only a legacy `prompt.pt`, or an uncompressed
`prompt.safetensors` (> 64 MB) or `meta.json` (> 1 MB) member inside an archive whose HTTP upload body was within the
`413` limit (rejected as an invalid archive payload during zip validation, not as an oversized HTTP body).

## GET /speakers

Response `200`:

```json
{"speakers": [{"id": "0", "name": "Speaker 0", "language": "en", "languages": ["en"]}, ...]}
```

`ARGUS_ECHO_MISO_NUM_SPEAKERS` (2) entries. Miso has no named voices; use these ids as
`speaker`, or use a clone.

## GET /health

Response `200`:

```json
{
  "status": "ok",
  "busy": true,
  "active": {"request_id": "…", "endpoint": "stream", "busy_s": 3.2},
  "engine": "miso",
  "model": "MisoLabs/MisoTTS",
  "device": "cuda",
  "model_state": "gpu",
  "sample_rate": 24000,
  "storage": "local",
  "keep_alive_gpu": 300.0,
  "keep_alive_cpu": 0.0,
  "idle_s": 12.4,
  "error": null,
  "rss_mb": 2150.3,
  "gpu": {"allocated_mb": 16890.2, "reserved_mb": 17204.0, "total_mb": 24564.0}
}
```

The body also carries `capabilities`, `image` and argus-cortex's `ServiceHealth` fields (`service`, `version`,
`started_at`, `checks`, `build`, `peer` and the rest), described in
[api.md](api.md#health-and-lifecycle).

- `status`: `ok`, or `degraded` (still `200`) while `model_state` is `error`.

- `model_state`: `unloaded`, `loading`, `cpu`, `gpu` or `error`. In `error`,
  `error` holds the last load failure; the next request tries to load again.
- `busy`: `true` while a request holds the GPU lock, else `false` (the
  argus-cortex `ResidentHealth` contract).
- `active`: the request holding the GPU lock, or `null`.
- `idle_s`: seconds since the last request, only in the `gpu` and `cpu` states.
- `503 {"status": "loading"}` while the model loads.
- `503` with `"status": "stuck"`, the fields above and `stuck_after_s` when the GPU lock has been
  held longer than any generation could take (`ARGUS_ECHO_MISO_STUCK_AFTER_S`). With
  `ARGUS_ECHO_MISO_STUCK_EXIT=1` (default) the process exits with code 70 soon after, so a
  container restart policy brings it back.

## GET /media/{key}

Serves generated audio from the local storage backend by storage key, for
example `generated/voice/<uuid>.wav` (the `audio_url` of `POST /synthesise`).
Only keys under `generated/` are served: a clone's files (`voice_clones/<id>/...`)
are `404` here and leave the engine only through the clone routes. `404` if the
file is missing, or always when `ARGUS_ECHO_MISO_STORAGE_BACKEND=s3` (URLs then point at S3
directly).

## Admin

These routes need `Authorization: Bearer <ARGUS_ADMIN_TOKEN>` and answer
`401` without it. While `ARGUS_ADMIN_TOKEN` is empty they answer `503`; the only
opt-out is for a server run by hand on loopback ([api.md](api.md#security)). The clone routes
(`/clone-voice`, `/clones/import`, `/clones/{companion_id}/download`,
`DELETE /clones/{companion_id}`) need a named consumer's token from
`ARGUS_ECHO_CLONE_TOKENS`: `401` without one, and `503` while none is configured. `ARGUS_ECHO_CLONE_INSECURE=1` opens
all four, only while no token is configured and only on a loopback bind ([api.md](api.md#security)). Synthesis
(`/synthesise`, `/synthesise/stream`) in an owned clone's voice needs its owner's token
([owners](api.md#clone-owners)); no other route has authentication: see [Security](api.md#security).
That includes `GET /clones`, on purpose (the Wyoming bridge reads it without a token): anyone who can reach the
port sees every stored clone's `companion_id`, `voice_clone_id`, name, `owner` and the rest of its `meta.json`,
other consumers' clones included. It gives no audio and no transcript: the reference transcript is kept in
the stored prompt, and a `ref_text` or `reference_text` field found in a `meta.json` is left out of the listing. An
owned clone's id is no use for synthesis, download, replace or delete without its owner's token.

| Route | Effect | Response |
| --- | --- | --- |
| `POST /admin/evict` | Move the model from GPU to CPU RAM | `{"status": "evicted", "model_state": "cpu"}` |
| `POST /admin/unload` | Drop the model and free GPU and RAM | `{"status": "unloaded", "model_state": "unloaded"}` |
| `POST /admin/wake` | Load (or promote) the model to the GPU now | `{"status": "ready", "model_state": "gpu"}`, or a [load error](#status-codes-shared-by-the-synthesis-routes) |
