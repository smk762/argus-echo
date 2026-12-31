# The echo contracts

Echo has one contract per capability: **text to speech** (`tts`, below) and **speech to text** (`stt`,
[at the end](#speech-to-text)). Every engine of a capability is its own HTTP server with the same routes and
request fields, so a client can switch engines by changing a URL. The Python statement is
[src/argus_echo/contract/](../src/argus_echo/contract/) (`tts.py`, `stt.py`), and `argus-echo check <url>` tests a
running engine against the capabilities its `/health` names.

Per-engine detail: [Miso](miso-api.md) (the most complete reference; most of it holds for every engine),
[XTTS-v2](xtts.md), [Qwen3-TTS](qwen.md), [Grok Voice](grok.md) (hosted by xAI).

## Text to speech

The `tts` contract, served by **Miso**, **XTTS-v2**, **Qwen3-TTS** and **Grok Voice** (each advertises
`capabilities: ["tts"]`). Grok is hosted: it relays to xAI's API and runs no model ([grok.md](grok.md)). Its two
synthesis routes differ from the other engines' in one way: they need a consumer's bearer token
([Security](#security)), because xAI bills each utterance.
Its Python statement is [src/argus_echo/contract/tts.py](../src/argus_echo/contract/tts.py).

### Routes

| Method | Path | Miso | XTTS-v2 | Qwen3-TTS | Grok |
| --- | --- | --- | --- | --- | --- |
| POST | `/synthesise` | yes | yes | yes | yes |
| POST | `/synthesise/stream` | yes | yes | yes, one sentence at a time | yes |
| POST | `/clone-voice` | yes | yes | yes | one clip; xAI Enterprise only, else `403` |
| POST | `/analyze-clips` | yes | yes | yes | no |
| GET | `/clones` | yes | yes | yes | yes |
| GET | `/clones/{companion_id}/download` | yes | yes | yes | no |
| DELETE | `/clones/{companion_id}` | yes | yes | yes | yes |
| POST | `/clones/import` | yes | yes | yes | no |
| GET | `/speakers` | yes | yes | yes | yes, loads nothing |
| GET | `/health` | yes | yes | yes | yes |
| POST | `/admin/{evict,unload,wake}` | yes | yes | yes | no |
| POST | `/admin/load` | no | yes | yes | no |
| GET | `/media/{key}` | local backend only | no | no | yes |

Each engine serves one delete route, `DELETE /clones/{id}`; there are no aliases. The parameter is the bare
`companion_id` on Miso, XTTS-v2 and Qwen3-TTS. On Grok it is `{voice_id}`, which is xAI's own id for the custom
voice (the engine's `companion_id` for that clone, and the `voice_clone_id` to synthesise with). Grok forwards the
delete to xAI's `DELETE /v1/custom-voices/{voice_id}`; that is xAI's API, not a route the engine serves, so a client
calls only `DELETE /clones/{id}`. Grok's delete needs a consumer token like the other engines', and a voice made
through `/clone-voice` is deleted only by the consumer that made it; a voice with no recorded owner (one made in
the xAI console) is deleted by no consumer's token (see [Clone owners](#clone-owners)).

Every engine listens on `8031` inside its container. [compose.yaml](../compose.yaml) publishes Miso on `8140`,
XTTS on `8141`, Qwen on `8142`, Whisper (speech to text) on `8144` and Grok on `8145`.

### Synthesis

`POST /synthesise` and `POST /synthesise/stream` take the same JSON body:

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `text` | string | required | |
| `voice_clone_id` | string | `null` | A stored clone. Wins over `speaker` and, on Qwen, `voice_description`: a request with both is spoken by the clone on the `base` slot (`model: base`, `X-Echo-Model: base`) |
| `speaker` | string | `null` | A built-in speaker from `GET /speakers` |
| `language` | string | `"en"` | ISO code. Miso: English only; any other language is `422` (`en-US`, `en_GB` are accepted). XTTS: 17 languages. Qwen: 10 (`en`, `zh`, `ja`, `ko`, `de`, `fr`, `ru`, `pt`, `es`, `it`) |
| `voice_description` | string | `null` | Qwen only: describe the voice, and a built-in speaker (`speaker`, else `ARGUS_ECHO_QWEN_DEFAULT_SPEAKER`, else the first listed) is steered by it as an instruction. Needs the 1.7b CustomVoice model: on 0.6b it is `422`, since that model ignores instructions. Ignored elsewhere |
| `instruction` | string | `null` | Qwen only: delivery instruction for a built-in speaker. Applied by the 1.7b model only; the 0.6b one ignores it. Ignored elsewhere |
| `emotion` | string | `"neutral"` | Qwen only: a preset `instruction`, with the same 1.7b-only limit. Ignored elsewhere |
| `speed` | number | `null` | Every engine: speaking-rate multiplier, `0.7` to `1.5` (Grok's, i.e. xAI's, range). A value outside it is clamped, not refused; unset, not positive or not finite is `1.0`. XTTS passes it to inference, Grok to xAI, and Miso and Qwen time-stretch their output after synthesis (pitch kept; Miso per streamed chunk, so speed-adjusted stream audio differs from `/synthesise` for the same seed and speed—see [Reproducibility](#reproducibility)—and Qwen per sentence). `1.0` leaves the audio untouched |
| `device` | `"cpu"` | `null` | XTTS only: run without promoting the model to the GPU (a client sends it when argus-iris refuses its GPU lease); any other value is `422`. A model already on the GPU runs there. Miso and Qwen accept it and ignore it. See [xtts.md](xtts.md#gpu-memory-and-cpu-fallback) |
| `seed` | integer | `null` | Every engine: seeds python's, numpy's and torch's (CPU and every CUDA device) RNGs for this request, `0` to `4294967295` (anything else is `422`). What it makes reproducible differs by engine and route: see [Reproducibility](#reproducibility) |
| `temperature`, `topk`, `context` | | | Miso only; see [miso-api.md](miso-api.md) |
| `text_normalization`, `replace`, `optimize_streaming_latency` | | | Grok only; see [grok.md](grok.md#request-fields). Grok speaks xAI's 20 languages, and ignores `seed` (xAI has none) |

An engine ignores fields it has no use for instead of refusing them, so one request body works on all three. The
exception is a `language` the engine cannot speak: Miso refuses it rather than mispronounce it.

`/synthesise` stores a WAV and returns `{"audio_url", "duration", "duration_seconds", "format", "seed"}` (`seed`
is the seed applied, or `null` when unseeded or unsupported — Grok always returns `null`). XTTS adds `device`: where it ran (`cpu` or its `ARGUS_ECHO_XTTS_DEVICE`). XTTS and Qwen add
the weights that generated this utterance: `checkpoint` (the name loaded with `/admin/load`, or `null` for stock)
and `weights_fingerprint` (see [Weights fingerprint](#weights-fingerprint)). Qwen also adds `model`, the slot that
spoke it: `base` for a `voice_clone_id`, `custom_voice` for a built-in `speaker` and a `voice_description`; its
`checkpoint` and `weights_fingerprint` are that slot's. Every TTS engine also returns `engine`, `model`
(Qwen's slot, XTTS's checkpoint or `xtts-v2`, Miso's `ARGUS_ECHO_MISO_MODEL`, Grok's voice id), `clone` (the
`voice_clone_id`, or `null`) and `renderer` (`local` on Miso, XTTS and Qwen; `xai` on Grok, where a third party
rendered the audio).

`/synthesise/stream` answers `200` with `Content-Type: application/octet-stream` and the PCM layout in headers:

| Header | Value on every engine today |
| --- | --- |
| `X-Sample-Rate` | `24000` |
| `X-Audio-Format` | `pcm_f32le` (little-endian float32 in [-1, 1]) |
| `X-Channels` | `1` |
| `X-Echo-Watermark` | `none` on Miso, XTTS and Qwen: the stream carries no AI-generated-audio watermark. `unknown` on Grok: xAI rendered it and the relay doesn't check for a mark. An engine from before this header sends none; read that as `unknown` |

**Watermarking is a per-route property, not per-engine**: it holds for the route that produced the audio, never for
the engine as a whole. Miso's `/synthesise` marks the stored clip and its `/synthesise/stream` cannot, because the
mark needs the whole clip ([Security](#security)); so the stream route is unmarked for Miso even though the engine is
watermarked. A client that treats an engine as watermarked and plays its stream gets unmarked audio. Read
`X-Echo-Watermark` on the stream itself and label the audio yourself unless it says the audio is marked.

XTTS also sends `X-XTTS-Device`: where the stream runs (`cpu` or its `ARGUS_ECHO_XTTS_DEVICE`). XTTS and Qwen send the
weights generating the stream, with the other headers, before the first byte:

| Header | Engines | Value |
| --- | --- | --- |
| `X-Echo-Checkpoint` | XTTS, Qwen | The checkpoint name, percent-encoded (`forge/run%207`); empty for stock weights |
| `X-Echo-Weights` | XTTS, Qwen | The [weights fingerprint](#weights-fingerprint) |
| `X-Echo-Model` | every TTS engine | Qwen: `base` or `custom_voice`, as `model` above. Miso: `ARGUS_ECHO_MISO_MODEL`. XTTS: the checkpoint, or `xtts-v2` for stock. Grok: the voice id. Percent-encoded |
| `X-Echo-Engine` | every TTS engine | `miso`, `xtts-v2`, `qwen-tts` or `grok` |
| `X-Echo-Clone` | every TTS engine | The `voice_clone_id` that spoke it, as the request sent it (full key or bare id), percent-encoded; empty when none was used |
| `X-Echo-Renderer` | every TTS engine | `local` on Miso, XTTS and Qwen; `xai` on Grok (a third party rendered the audio) |

These (and the `/synthesise` fields) are read under the request's model lease, which it holds until the last
byte. `/admin/load` answers `409` while any lease is held, so the weights can't change between the header and the
end of the utterance. **Pin the fingerprint from each response, not from `/health`**: the engine is shared, and
another client can load other weights between your `/health` read and your request (or swap A, B and back to A).
`/health`'s `weights.files` is also `null` until the first load, and both engines load lazily.

Read the format from the headers rather than assuming it. Errors found before audio starts (validation, model
loading, out of memory, busy) are normal JSON errors; once the `200` is sent, a failure can only end the stream
early. Every engine then aborts the response: the connection closes without the chunked body's terminator, so the
client sees an incomplete response (a transport error), never a clean end of truncated audio. **A stream that ends
cleanly is the whole utterance; treat a transport error as a failed render and discard its audio.** XTTS aborts when
generation fails and when its client took nothing for the stall timeout, Qwen when a sentence after the first
fails, and Grok when xAI's stream breaks. How soon audio starts
differs: Miso and XTTS stream within a sentence, while Qwen splits the text into sentences and sends each one as
soon as it is rendered (the first byte comes after the first sentence). Qwen
renders that first sentence before answering `200`, so an error in it is still a JSON error. When the client
disconnects, XTTS stops at the next chunk and Qwen starts no further sentence (the one in progress finishes).

Busy, loading and out-of-memory answers are `503`, with `Retry-After` where the engine knows a good wait. XTTS
answers a model it cannot move onto the GPU with `503`, the reason in `error` and `Retry-After:
$ARGUS_ECHO_XTTS_OOM_RETRY_AFTER_S`, unless `ARGUS_ECHO_XTTS_CPU_FALLBACK` (the default) runs the request on the CPU instead. For that
long after a promotion runs out of memory XTTS doesn't try another: requests run on the CPU (or get the `503`)
without moving the weights. `POST /admin/wake` still tries at once.

### Reproducibility

`seed` is applied at the start of each generation, in the thread that generates: python's `random`, numpy's global
RNG and `torch.manual_seed` (the CPU generator and every CUDA device's). Every engine samples from torch's
process-wide RNG, so no other generation may draw from it in between. Miso generates one request at a time anyway
(its GPU lock). XTTS and Qwen let unseeded requests generate side by side, as before; a seeded generation waits
for those, runs alone, and holds new ones back until it ends. A seeded XTTS stream therefore blocks every other
XTTS generation for as long as it runs. Generations wait on their own threads (`ARGUS_ECHO_XTTS_GENERATION_THREADS`,
`ARGUS_ECHO_QWEN_GENERATION_THREADS`, default 8), never in the pool the engine's other work shares, and a wait longer than
`ARGUS_ECHO_XTTS_RNG_WAIT_S` / `ARGUS_ECHO_QWEN_RNG_WAIT_S` (default 60 s; `0` waits for ever) is a `503` with `Retry-After: 5`. A
seeded XTTS stream waits before its `200`, so that `503` comes instead of an empty stream, and one whose client
takes nothing for `ARGUS_ECHO_XTTS_RNG_WAIT_S` ends early, so a stalled client can't hold the others back for longer.

Same seed means same audio only when everything else is the same too:

- the text, `language`, voice (`voice_clone_id` or `speaker`; Qwen's `voice_description`, `instruction`,
  `emotion`; Miso's `temperature`, `topk`, `context`) and `speed`;
- the weights: compare `/health` `weights` (file hashes), since `/admin/load` can change them;
- the engine's sampling settings (`ARGUS_ECHO_XTTS_TEMPERATURE`, `ARGUS_ECHO_XTTS_STREAM_CHUNK_SIZE`, `ARGUS_ECHO_QWEN_MAX_NEW_TOKENS`, ...);
- the device: a CPU run and a GPU run draw different random numbers and compute in different precision. **XTTS can
  run a request on the CPU** (`device: "cpu"`, or the CPU fallback when the GPU has no room), so check `device` in
  the response (`X-XTTS-Device` on a stream) and compare only runs on the same one. Qwen and Miso always generate
  on their configured device;
- the image and the GPU model: compare `/health` `image`, both its release and its `runtime` (torch, CUDA, cuDNN
  and the engine library versions), not the revision alone. From 0.3.0 the XTTS, Qwen and Miso images pin every
  package to an exact version (`engines/<engine>/constraints.txt`; Miso's `uv.lock` plus `server-constraints.txt`),
  so one revision builds one stack; `runtime` still says what is actually running. The driver version isn't
  there; take it from the host.

**Measured.** On 2026-11-22 each case below ran twice with seed 42 and once with seed 43, and the outputs were
compared byte for byte (SHA-256 of the WAV `/synthesise` stores, or of the PCM `/synthesise/stream` sends). Every
seed-42 pair was **identical**, and every seed-43 run **differed**:

| | XTTS-v2 | Qwen3-TTS |
| --- | --- | --- |
| Server code | this repo at `b3d78d8` | this repo at `b3d78d8` |
| Runtime | image `argus-echo-xtts:0.1.0` (revision `d7092cd`; torch 2.6.0+cu124, coqui-tts 0.28.0) with that `xtts_server.py` mounted over it | torch 2.6.0+cu124, qwen-tts 0.1.1, transformers 4.57.3 (not an image: the qwen image installs unpinned versions) |
| Model | stock XTTS-v2, `cuda:0` (`device: "cuda:0"` on every run) | stock 0.6B Base and CustomVoice, `cuda:0` |
| Built-in voice | studio speaker `Aaron Dreschner` | speaker `aiden` (CustomVoice) |
| Clone | `/clone-voice` from the bundled public-domain clip (`src/argus_echo/assets/jfk.flac`, 24 kHz) | the same clip (Base) |
| Routes, each voice | `/synthesise` (one sentence), `/synthesise/stream` (two sentences) | the same |

The GPU was an RTX 3090 (driver 580.178.04). Not measured: Miso, Qwen 1.7B, a fine-tuned checkpoint, XTTS's CPU
path, other GPU models or torch versions, and the published 0.1.1+ images. Treat those as the "expected" rows
below until someone hashes two runs.

**Measured again on Python 3.12 and 3.13** (2026-12-23, #232). The same cases, seeds and comparison ran on four
images built from this repo: XTTS and Qwen on `python:3.12-slim` (`dev` at `079d4bf`) and on `python:3.13-slim`
(#198), with the pinned stack in each (torch 2.6.0+cu124, cuDNN 9.1.0; coqui-tts 0.28.0 with transformers 4.57.5,
qwen-tts 0.1.1 with transformers 4.57.3), stock weights on `cuda:0`. On each image every seed-42 pair was
**identical** and every seed-43 run **differed**. The 3.12 and 3.13 images also gave the **same bytes as each
other** in every case, so the interpreter version changes no audio. The GPU was an RTX 4060 (driver 610.43.02),
so this adds a second GPU model; outputs were not compared between the 3090 and the 4060, or with the 3.11 image.

With everything above fixed, the table says what to expect for each engine; the measured cases are marked.

| Engine | `/synthesise`, same seed twice | `/synthesise/stream`, same seed twice | Stream vs `/synthesise` |
| --- | --- | --- | --- |
| Miso | Expected identical | Expected identical | Different audio: the stream decodes incrementally and is not watermarked; `/synthesise` decodes once and watermarks |
| XTTS-v2 | **Measured identical** (built-in speaker and clone, setup above); expected elsewhere (one seed; the text's sentences sample in order) | **Measured identical** (built-in speaker and clone, setup above); expected elsewhere if `ARGUS_ECHO_XTTS_STREAM_CHUNK_SIZE` is the same: tokens sample in the same order, under one seed, for the whole stream | Different audio: `inference_stream` decodes chunk by chunk with a cross-fade and takes latents from the sampler, while `inference` runs a second GPT pass and decodes once |
| Qwen3-TTS | **Measured identical** (0.6B, built-in speaker and clone, setup above); expected elsewhere (one seed, one generation over the whole text) | **Measured identical** (0.6B, built-in speaker and clone, setup above); expected elsewhere: sentence *i* (from 0) is generated alone with seed + *i* | Different audio for more than one sentence (each sentence is generated alone); the first sentence equals `/synthesise` of that sentence alone with the same seed |

**Why "expected", not "guaranteed".** The engines run without `torch.use_deterministic_algorithms(True)` (some
kernels have no deterministic version, and the rest cost speed), and PyTorch only promises run-to-run identical
results on CUDA under that setting. In practice the forward-pass kernels these models use (cuBLAS matmuls, SDPA
attention, cuDNN convolutions with `cudnn.benchmark` off) give the same bits on the same GPU for the same shapes,
but nothing enforces it, and one flipped bit in a logit can change a sampled token, after which the rest of the
audio differs completely, not slightly. A stream the client abandons ends early: what it sent matches the start of
a full one.

### Voices

To clone a voice, use XTTS-v2: it is the suite's cloning engine (argus-echo#51; see
[voice-cloning.md](voice-cloning.md)). Its weights are non-commercial (Coqui Public Model Licence).

Built-in speakers (`GET /speakers` → `{"speakers": [{"id", "name", "language", "languages"}]}`):

- **Miso** has no real built-in voices: `0` and `1` are conversation turns, and without a clone the voice is
  different every time (unless the request sends a `seed`). Clone a voice for anything you keep.
- **XTTS-v2** has 58 studio speakers (`Claribel Dervla`, …), each able to speak any of its 17 languages.
- **Qwen3-TTS** has the CustomVoice model's speakers, which the 1.7b model steers by an `instruction` or a
  `voice_description`. Each speaker's `language` is its native one (`zh`, `en`, `ja`, `ko`; `null` if
  unknown); all of them speak every language in `languages`.

On XTTS and Qwen, `GET /speakers` loads the model if it is not loaded.

`POST /clone-voice` is `multipart/form-data` with one or more `audio` files, `reference_text` (the transcript;
Miso needs it), `companion_id` (`^[A-Za-z0-9_-]{1,64}$`) and optional `consent_id` (the consent record id
mask recorded; stored in the clone's `meta.json`, or on Grok in `GROK_DATA_DIR/consent.json` against xAI's
voice id). `ARGUS_ECHO_REQUIRE_CONSENT=1` refuses a clone, or an imported archive, that names none. Miso fills an empty `reference_text` from the
speech-to-text engine when `ARGUS_ECHO_MISO_STT_URL` names one (see [miso-api.md](miso-api.md#post-clone-voice)). A clone is stored as
`voice_clones/<companion_id>/prompt.safetensors` with a `meta.json`. To speak with it, send the `voice_clone_id` that
`/clone-voice` (and `/clones/import`, and each entry of `GET /clones`) returns, the full key
`voice_clones/<companion_id>/prompt.pt`, or the bare `companion_id`: Miso, XTTS and Qwen take both as the same clone,
with the same owner check. XTTS and Qwen up to 0.4.0 take only the full key and answer `422` to the bare id. (The
key is an identifier: it kept its old name when the stored file became `prompt.safetensors`.) A clone stored by an
older version is still a pickle at that key. No engine reads it: `422` naming the clone and
[the migration](voice-cloning.md#migrate-stored-clones), until that has run. The
clone-management routes (`/clones/{companion_id}/download`, `DELETE /clones/{companion_id}`) take the bare id.
**Clones are engine-specific**: each engine's prompt is its own format, which is why each engine gets its
own bucket. Every engine's download archive holds `prompt.safetensors` + `meta.json`, with the engine's own
tensors inside, and its import refuses an archive with only a pickled `prompt.pt` (a download from an older
version; re-export it from a current engine), because unpickling an upload can run code. `POST /clones/import`
answers `409` when the target id already has a clone, unless the form field `replace=true` is sent, `404` when
another consumer owns it ([owners](#clone-owners)), and `422` for an archive that is not this engine's format or
has a member compressed with anything but store or deflate (every engine's download is deflated). Miso and Qwen check both the archive's `meta.json` `engine` and the prompt
itself; XTTS checks the prompt metadata. See [qwen.md](qwen.md#clones). See
[voice-cloning.md](voice-cloning.md) for what makes a good reference.

## Health and lifecycle

`GET /health` is argus-cortex's `ResidentHealth`, which argus-iris reads: top-level `model_state` (`unloaded`,
`loading`, `cpu`, `gpu`, `error`), `busy`, `idle_s`, and a `gpu` memory block, plus `engine`, `model`,
`device` and `capabilities`. `engine` is exactly one of `miso`, `xtts-v2`, `qwen-tts`, `grok` or `whisper`, and clients
may key on it. `capabilities` lists the contracts the engine serves (`["tts"]` or `["stt"]`; `argus-echo check`
runs only those suites). Every echo engine names its capabilities. For one that doesn't (an older or third-party
engine: the key is missing, empty or not a list of strings, or `/health` can't be read), `check` **falls back** to
the `tts` checks and reports a `capabilities` line saying it did and why. That line is not a claim that the engine
serves `tts`.

Beside `capabilities`, two lists say what the engine supports, so a client needn't keep a per-engine table
(`EngineSupport` in [contract/tts.py](../src/argus_echo/contract/tts.py); `argus-echo check` reports them):

| Field | Engines | Value |
| --- | --- | --- |
| `languages` | every engine | The `language` codes it accepts, as it names them. Miso `["en"]`; XTTS its 17 (Chinese is `zh-cn`, though `zh` is accepted too); Qwen its 10; Grok xAI's 20, with their regions (`pt-BR`, `es-MX`, `ar-EG`, ...; a bare `pt` is accepted too); Whisper every language it can transcribe (none given still means detect) |
| `honoured_fields` | TTS engines | The optional request fields it applies; it accepts and ignores the contract's others. Miso `voice_clone_id`, `speaker`, `language`, `speed`, `seed`, `temperature`, `topk`, `context`. XTTS `voice_clone_id`, `speaker`, `language`, `speed`, `device`, `seed`. Qwen `voice_clone_id`, `speaker`, `language`, `voice_description`, `instruction`, `emotion`, `speed`, `seed`, less the three instruction fields on the 0.6b CustomVoice model (read from the loaded model, else `QWEN_MODEL_SIZE`). Grok `voice_clone_id`, `speaker`, `language`, `speed`, `text_normalization`, `replace`, `optimize_streaming_latency` (not `seed`) |

An engine from before these fields were added sends neither: treat that as unknown, not as empty. The Wyoming TTS bridge advertises
`languages` to Home Assistant (unless `ARGUS_ECHO_WYOMING_TTS_LANGUAGES` is set), and falls back to XTTS's list for an engine
without it.

The same `200` body is argus-cortex's `ServiceHealth`, the shape every Argus service answers `/health` with:

| Field | Value |
| --- | --- |
| `service_version` | The health contract's version (`1.1`) |
| `service` | `argus-echo`, on every engine; `engine` says which one |
| `version` | The echo release the image was built from (`image.version`), or `0.0.0+unknown` for a local build |
| `build` | The git commit (`image.revision`), or `null` |
| `status` | `ok`, or `degraded` when a required check failed. Both are `200` |
| `checks` | `{"model": {"ok", "detail", "latency_ms", "required"}}`: `ok` is false while `model_state` is `error` (the last load failed; the next request tries again) |
| `started_at` | When the process started (UTC) |
| `peer` | The container's `argus.peer` label (`miso`, `xtts`, `tts` for Qwen, `grok`, `whisper`), which compose passes as `ARGUS_PEER`; `null` when it was not told |
| `capabilities` | As above |
| `wire`, `read_only` | `{}` and `false`: echo's contracts carry no version number, and no engine has a read-only mode |

`GET /health?checks=0` skips the check. The route is not listed in the engine's `/openapi.json`.

It answers `503 {"status": "loading"}` while a model loads. XTTS also answers `503` with
`"status": "gpu_error"` after a CUDA error that is not an out-of-memory: such an error breaks the process's GPU
context, so the worker needs a restart. (An out-of-memory is a `503 GPU OOM` on the request and can be retried.)
Miso answers `503` with `"status": "stuck"` ([miso-api.md](miso-api.md#get-health)). These `503` bodies are the
engines' own, not `ServiceHealth` (whose `status` is only `ok`, `degraded` or `starting`): the ones with fields
keep every field above except the `ServiceHealth` ones. A client that knows only `ServiceHealth` should go by the HTTP
status and take any `503` as not ready. One that reads the body can tell them apart:

| `503` `status` | Engines | Nearest `ServiceHealth` meaning |
| --- | --- | --- |
| `loading` | Miso, XTTS, Qwen, Whisper | `starting`: wait and ask again |
| `gpu_error` | XTTS | None: the worker needs a restart |
| `stuck` | Miso | None: see [miso-api.md](miso-api.md#get-health) |

Two blocks identify what is running, so a client (argus-proof's run manifest) can pin it:

- `image` (every engine): `{"version", "revision", "runtime"}`. `version` and `revision` are the release (`0.2.0`)
  and git commit the image was built from, baked in as build args (`ECHO_VERSION`, `ECHO_REVISION`) by the release
  workflow; both are `null` for an image built without them (a local `docker compose build`). `runtime` names the
  library versions that shape the output, read once from the running process: `python`, and on the torch engines
  `torch`, `cuda` and `cudnn` (torch's own build), then each engine's libraries: `coqui-tts`, `transformers`,
  `torchaudio`, `numpy` (XTTS); `qwen-tts`, `transformers`, `accelerate`, `torchaudio`, `numpy` (Qwen); `moshi`,
  `tokenizers`, `torchaudio`, `numpy` (Miso); `faster-whisper`, `ctranslate2`, `nvidia-cublas-cu12`,
  `nvidia-cudnn-cu12`, `numpy` (Whisper). A library that isn't installed is `null`. Two builds of one revision can
  install different versions, which is why `runtime` is there. The image **digest** is not there: it only exists
  once the image is built, and a running container cannot read it (nor the OCI labels the release sets). Take it
  from whoever deployed the container (`docker inspect`, compose, iris), or record the tag.
- `weights` (XTTS, Qwen): `{"checkpoint", "fingerprint", "files"}`, plus `models` on Qwen. `checkpoint` is the
  name loaded with `POST /admin/load`, or `null` for the stock weights. `files` lists `{"name", "sha256", "bytes"}`
  for every file the last load of those weights read: hashed once, in the load's worker thread, never per request
  (an unchanged file is not even re-read on a later reload). Stock weights are hashed too, so either can be pinned.
  `fingerprint` is the [weights fingerprint](#weights-fingerprint) of all of `files`, computed with them. Qwen
  prefixes each name with its model slot (`base/model.safetensors`,
  `custom_voice/speech_tokenizer/model.safetensors`, ...) and adds `models`: per loaded slot,
  `{"checkpoint", "fingerprint"}`, where `checkpoint` is the name if that slot was loaded from the checkpoint (else
  `null`) and `fingerprint` covers only that slot's files. That per-slot fingerprint is the one a Qwen response
  reports. `files`, `fingerprint` and `models` are `null` until the selected weights have been loaded.

  When they change: only a load sets them. Evicting to the CPU and promoting back moves the same weights, so they
  stay as they were, with nothing hashed again. A full idle unload keeps the selection and its last hashes; the
  next request's lazy reload hashes the same files again (from a cache keyed by path, size and mtime, so unchanged
  files aren't read) and comes out with the same fingerprint, or a different one if a file changed on disk.
  `/admin/load` replaces them, and `/admin/unload` clears them (stock is selected; the next load hashes it). A
  failed load clears them, and so does a failed Qwen move between devices, which frees the models: nothing is
  loaded, so nothing is reported.

Each engine loads its model on first use and leaves the GPU after an idle period (`ARGUS_ECHO_MISO_KEEP_ALIVE_GPU`,
`ARGUS_ECHO_XTTS_KEEP_ALIVE_GPU`, `ARGUS_ECHO_QWEN_KEEP_ALIVE_GPU`). The admin routes move it on demand:

| Route | Effect |
| --- | --- |
| `POST /admin/evict` | GPU to CPU RAM (stays warm) |
| `POST /admin/unload` | Free GPU and RAM. On XTTS and Qwen it also drops a loaded checkpoint: the next load is stock |
| `POST /admin/wake` | Load onto the GPU now |
| `POST /admin/load` | XTTS and Qwen: replace the loaded weights with a fine-tuned checkpoint (below) |

**What stays on the GPU.** Evicting or unloading moves every weight off the GPU and returns torch's allocator cache
to the driver, so `gpu.reserved_mb` falls to about 0. What remains is the process's CUDA context, a few hundred MB
(about 320 MB on an RTX 3090 for XTTS or Qwen) that torch can neither see nor free: only ending the process returns
it. `gpu.cuda_context` (XTTS, Qwen) says whether the process holds one. iris measures what each process holds on its
own, and its `restart_residual_mb` rule restarts a resident that is unloaded but still holds that much.

### Weights fingerprint

One sha256 that names a set of weight files, so a response can say which weights produced it. Recompute it from
`/health`'s `weights.files` (or with `argus_echo.contract.weights_fingerprint`):

1. Take the files: all of `weights.files` for XTTS's fingerprint and for Qwen's top-level `weights.fingerprint`;
   for a Qwen slot (`weights.models.<slot>.fingerprint`, and what a Qwen response reports), only the files whose
   `name` starts with `<slot>/` (`base/` or `custom_voice/`).
2. Make one line per file: `<name>:<sha256>`, with `name` exactly as listed, **the slot prefix kept** on Qwen, and
   `sha256` as listed (lowercase hex). Each line ends with a line feed (`\n`, 0x0A), the last one included.
3. Encode each line as UTF-8 and sort the lines byte-wise (on the whole line, not just the name).
4. Concatenate them, take the sha256 of those bytes, and write it as 64 lowercase hex digits.

XTTS uses the same recipe; its names have no prefix. Worked example (the sha256 values are those of the strings
`weights`, `config` and `base`), Qwen with three files:

| `name` | `sha256` |
| --- | --- |
| `custom_voice/model.safetensors` | `9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c` |
| `custom_voice/config.json` | `b79606fb3afea5bd1609ed40b622142f1c98125abcfe89a76a661b0e8e343910` |
| `base/model.safetensors` | `cae662172fd450bb0cd710a769079c05bfc5d8e35efa6576edc7d0377afdd4a2` |

The `custom_voice` fingerprint hashes these 2 lines (in this order, each ending in `\n`):

```
custom_voice/config.json:b79606fb3afea5bd1609ed40b622142f1c98125abcfe89a76a661b0e8e343910
custom_voice/model.safetensors:9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c
```

and is `b955ea711653a31092cf4acad596e71ac31cb8f85c6feabe209f32ada86fecfb`. The `base` fingerprint (one line) is
`8763f2a5235402fc83d026fd46b563e7fa6c7b0c9d12a3cad770d4856148eebc`, and all three files together (the top-level
`weights.fingerprint`) give `e205d97735019470b091f339590c5f050f068b0f7817439400ed4337db73c89c`. For XTTS, the files
`config.json` with sha256 `b79606fb3afea5bd1609ed40b622142f1c98125abcfe89a76a661b0e8e343910` and `model.pth` with
`9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c` (the hashes above of `custom_voice/config.json`
and `custom_voice/model.safetensors`) give `311b8ed7abed4ae45274fedccda241ff6d0a129db13ea34b25b9fe0431de2649`. The engines' tests and the package's assert
these digests with the code's own function, so these docs and the code can't drift apart unnoticed.

### Fine-tuned checkpoints

`POST /admin/load {"checkpoint": "<name>"}` (XTTS and Qwen; Miso has no such route) loads a fine-tuned checkpoint
in place of the stock weights, so iris or argus-proof can swap checkpoints between runs without restarting the
container. It needs the admin bearer like every `/admin/*` route. `<name>` is a directory under the engine's
checkpoint root (`XTTS_CHECKPOINT_ROOT`; `TTS_CHECKPOINT_ROOT` for Qwen, which compose mounts read-only from
`QWEN_CHECKPOINT_ROOT`), and may be nested (`forge/run-7`). `{"checkpoint": null}` loads the stock weights.

The name is resolved with argus-cortex's `safe_join`, and the directory is checked before anything is unloaded:

| Status | When |
| --- | --- |
| `200` | Loaded: `{"status": "loaded", "model_state", "weights", "gpu"}` (Qwen adds `slot`) |
| `400` | The name escapes the root (`..`, an absolute path, a symlink out of it, a file in it that links out) |
| `404` | No such directory |
| `409` | Busy: a request holds the model. Nothing changes; retry when `/health` says `busy: false` |
| `422` | Not a checkpoint this engine loads (what each needs: [xtts.md](xtts.md#fine-tuned-checkpoints), [qwen.md](qwen.md#fine-tuned-checkpoints)), or no `checkpoint` key |
| `500` | The load itself failed. Nothing is loaded, `model_state` is `error` and the stock weights are selected, so the next request loads stock |
| `503` | No checkpoint root is configured, or the admin token is unset |

A load waits for a load or move already in progress, frees the old weights, and loads the new ones as a task that
a disconnecting client cannot cancel half-way. Synthesis that arrives meanwhile gets `503 Model(s) still loading`.
XTTS loads onto the CPU (the next request promotes it, as after any load); Qwen loads straight onto `ARGUS_ECHO_QWEN_DEVICE`.

The checkpoint stays selected until the next `/admin/load` or `/admin/unload`: the idle eviction and unload keep
it, so the next request reloads the same weights. If that reload fails (the directory was removed or a file in it
is unreadable), the request that triggered it fails, the checkpoint is dropped and stock is selected, as after a
failed `/admin/load`: the next request loads stock, and responses and `/health` say `checkpoint: null`.
`/admin/unload` (iris sends it too, to free memory) returns to stock. Clones are conditioning computed by whichever
weights were loaded when they were made; a clone made on the stock weights still works with a checkpoint, but to
compare checkpoints fairly clone the reference under each.

## Security

The `ARGUS_ECHO_*` settings below were `ECHO_*` (and `GROK_SYNTHESIS_INSECURE`). The old names are still read, with a
deprecation warning, and the new one wins when both are set. A caller that reads `ECHO_API_TOKEN` from the suite file
(argus-mask does) still needs that name there. An image built before the rename reads only the old names.

- `/admin/*` needs `Authorization: Bearer <ARGUS_ADMIN_TOKEN>` (argus-cortex's `admin_bearer`). With the token
  unset the routes answer `503`, and the answer says what is missing. The only way past that is the suite's one
  development opt-out: `ARGUS_ADMIN_INSECURE` exactly `1`, on a server listening on loopback
  (`UVICORN_HOST=127.0.0.1`) with `ARGUS_PUBLISHED_BIND` set to a loopback address.
  The images listen on every interface, so under compose the token is always required.
- **Grok spends money, so its synthesis needs a token.** Every utterance on the grok engine is billed to the
  operator's xAI team. On that engine `POST /synthesise` and `POST /synthesise/stream` take the clone routes'
  named consumer tokens (next item): an `ARGUS_ECHO_CLONE_TOKENS` bearer, `401` without one, `503` while none is
  configured. Their development opt-out is their own, `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE=1` (the same values and loopback
  rule as `ARGUS_ECHO_CLONE_INSECURE`); `ARGUS_ECHO_CLONE_INSECURE` opens only the clone routes, never Grok's synthesis. `ARGUS_ECHO_GROK_MAX_CHARS` limits each request, and the engine refuses synthesis with `429` once it has sent
  `ARGUS_ECHO_GROK_DAILY_CHARS` characters (default 250,000) in a UTC day ([grok.md](grok.md#the-key-and-login)).
- **The clone routes need a named consumer's token.** `POST /clone-voice`, `POST /clones/import`,
  `GET /clones/{companion_id}/download` and `DELETE /clones/{companion_id}` (on Grok, `/clone-voice` and
  `DELETE /clones/{voice_id}`) need `Authorization: Bearer <token>`, where the token is one of `ARGUS_ECHO_CLONE_TOKENS`
  (environment or suite file): comma- or space-separated `consumer:token` pairs such as
  `argus-mask:<hex>,agent-composer:<hex>`. A consumer name is lower case (`a-z`, `0-9`, `.`, `_`, `-`), a token at
  least 16 characters; a malformed entry, or a token already given to another consumer, is skipped with a warning
  naming its position. The engine logs the consumer's name on every call (`clone_route_call`; never the token) and
  stores it as the clone's `owner` in `meta.json` on create and import (an imported archive's own `owner` is
  ignored). A missing or unknown token is `401`. **With no token configured the routes are closed (`503`)**, unless
  `ARGUS_ECHO_CLONE_INSECURE=1` (`1`, `true` or `yes`, for local development) opens them, and only on a loopback bind:
  the server listens on loopback (`UVICORN_HOST`; unset is every interface) and `ARGUS_PUBLISHED_BIND` is set and
  loopback, as for `ARGUS_ADMIN_INSECURE`, so it never opens them in a container. Their clones then have
  `owner: null`. `ARGUS_ADMIN_TOKEN` does not open them. On Miso, XTTS and Qwen only a clone's owner may download,
  replace or delete it ([Clone owners](#clone-owners)).
- **Grok checks the owner of a voice it made, and no other.** xAI keeps the voices and knows nothing of echo's
  consumers, so the engine records the consumer behind each `/clone-voice` in `GROK_DATA_DIR/owners.json`, and
  `DELETE /clones/{voice_id}` answers `404` to anyone else ([Clone owners](#clone-owners)). A voice with no record
  there (made in the xAI console, or before owners were recorded, or after `owners.json` was lost with
  `GROK_DATA_DIR`) is nobody's: every consumer's token gets the same `404`, and xAI is not called. Delete such a
  voice in the xAI console, or add `"<voice_id>": "<consumer>"` to `owners.json` to give it to a consumer. Keep
  `GROK_DATA_DIR` on a volume, or the records go with the container.
- Miso's `GET /media/{key}` serves generated audio (`generated/...`) only, never a clone's files.
- **Miso, XTTS and Qwen speak in an owned clone's voice only for its owner.** `POST /synthesise` and `POST /synthesise/stream`
  with an owned clone's `voice_clone_id` need the owner's `ARGUS_ECHO_CLONE_TOKENS` bearer; any other caller, anonymous
  included, gets the `422` a missing clone gets ([Clone owners](#clone-owners)).
- **An optional caller bearer covers the routes that had no token.** `ARGUS_ECHO_API_TOKEN` (environment or suite file)
  is checked with argus-cortex's `check_bearer`. `GET`, `HEAD` and `OPTIONS` pass, so `/health` and `GET /clones`
  stay reachable (the Wyoming bridge reads `/clones`). Writes that already take `ARGUS_ADMIN_TOKEN` or
  `ARGUS_ECHO_CLONE_TOKENS` keep that check. Every other write — synthesis on Miso, XTTS and Qwen, `/analyze-clips`,
  Whisper's `/transcribe`, `/transcriptions` and `/transcribe/stream` — takes `Authorization: Bearer
  $ARGUS_ECHO_API_TOKEN` once the token is set, on loopback too. On Miso, XTTS and Qwen, a named consumer's
  `ARGUS_ECHO_CLONE_TOKENS` bearer also satisfies that check, so a caller speaking in an owned clone only needs its
  consumer token on the single `Authorization` header (and `ARGUS_ECHO_API_TOKEN` never satisfies clone ownership).
  With `ARGUS_ECHO_API_TOKEN` unset those routes stay open on a loopback bind (compose's default `ECHO_BIND=127.0.0.1`)
  and close off loopback (`503` while no token is configured; `401` once `ARGUS_ECHO_API_TOKEN` or, on Miso/XTTS/Qwen,
  `ARGUS_ECHO_CLONE_TOKENS` is set). Compose passes `ECHO_BIND` into the container as `ARGUS_PUBLISHED_BIND`, because
  the image listens on `0.0.0.0`. In compose, the Wyoming TTS bridges send `ARGUS_ECHO_WYOMING_<ENGINE>_TOKEN` when set
  and `wyoming-whisper` sends `ARGUS_ECHO_WYOMING_WHISPER_TOKEN`; none falls back to `ARGUS_ECHO_API_TOKEN`. A bridge run by hand
  does fall back to it (from its environment or the suite file) when `ARGUS_ECHO_WYOMING_TTS_TOKEN` / `ARGUS_ECHO_WYOMING_ASR_TOKEN` is unset or empty
  (a whitespace-only value sends no token and does not fall back), but only while it listens on loopback or a
  Unix socket: Wyoming has no authentication, so on any other address it sends no
  token and logs why. It listens on `127.0.0.1` unless `ARGUS_ECHO_WYOMING_URI` (or `--uri`) says otherwise; compose sets
  `0.0.0.0` inside each bridge's container, where `WYOMING_BIND` limits who reaches the published port. A bridge's own
  token is sent whatever it listens on, so firewall a port you open to other hosts.
  `compose.yaml` publishes engine ports on `ECHO_BIND` and Wyoming ports on `WYOMING_BIND`; both default to
  `127.0.0.1`, so by default only the host itself reaches them. Widen `ECHO_BIND` only with `ARGUS_ECHO_API_TOKEN`
  (or `ARGUS_ECHO_CLONE_TOKENS` for TTS consumers) set,
  or put a gateway in front that authenticates callers and owns the `companion_id` namespace. Reach an engine
  from another machine over https (an `https://<service>.smk.dog`-style front), so a bearer token never crosses
  the network in cleartext.
- **A GPU engine never hands a token to a plain-http broker** (argus-cortex's broker client). With
  `ARGUS_GPU_BROKER_URL` plain `http://` to a host that is not loopback or listed in `ARGUS_PLAIN_HTTP_KEY_HOSTS`:
  a broker token is never sent, the broker counts as unreachable and leases come from
  `ARGUS_GPU_BROKER_FALLBACK` (default `lease`); with no broker token, the engine registers without its admin
  token, so the broker can't unload its models. A warning names the variable, never a token.
- A clone of a real person's voice needs their consent. argus-mask's Voices page records it
  (`argus_cortex.consent`). `/clone-voice` accepts that record's id as the form field `consent_id` and
  stores it in the clone's `meta.json` (Miso, XTTS, Qwen). Echo does not look the record up: the id is
  the caller's statement that consent exists. `/clones/import` keeps the `consent_id` in the archive's
  `meta.json`, if it has a valid one, and never keeps that of a clone it replaces. Default off, so a
  client that sends no id still clones. `ARGUS_ECHO_REQUIRE_CONSENT=1` (`1`, `true` or `yes`) refuses a
  clone, or an imported archive, that names none (`422`). To restore a backup made without one, add
  `consent_id` to the `meta.json` in the zip. On Grok the
  clone lives at xAI, which keeps the voice: the engine stores the id locally in
  `GROK_DATA_DIR/consent.json` against xAI's voice id, and the consent wording must cover sending the
  voice to that third party. Keep `GROK_DATA_DIR` on a volume, or the records go with the container.
  (`argus_cortex.consent`); calling `/clone-voice` directly records nothing.
- **Watermarking stays as each engine already does it, is a per-route property, and echo offers no detection
  route.** Miso keeps its existing SilentCipher mark on `/synthesise` and does not watermark `/synthesise/stream`
  (the mark needs the whole clip; [miso-api.md](miso-api.md)); the stream route is unmarked for Miso even though the
  engine's stored clips are marked. Every engine's stream says so in
  [`X-Echo-Watermark`](#synthesis), which describes the route that produced the audio, not the engine. Miso's
  watermark key is unchanged. XTTS and Qwen add no mark, and
  echo does not add one. Grok adds none of its own:
  [xAI's watermarking docs](https://docs.x.ai/developers/advanced-api-usage/watermarking) state that voice API
  audio is watermarked by default, and that a team can opt a voice model out except when the end user is in the
  EU, the EEA or California, or the request sends `x-watermark: true`. The Grok relay
  does not read or forward `x-watermark`. This team's Console setting was not measured: the default is what
  the vendor docs state, not a live check of this deployment ([grok.md](grok.md#watermarking)).

### Clone owners

Every TTS engine records the calling consumer as a clone's `owner` and enforces the same rule for **owned** clones (#141):
only the recorded owner may download (`GET /clones/{id}/download`), delete (`DELETE /clones/{id}`), or overwrite it
(`/clone-voice` under its id, with or without Qwen's `replace`, or `/clones/import` onto it, `replace=true` or not).
Another caller — including an anonymous one under `ARGUS_ECHO_CLONE_INSECURE=1`, which names no consumer — gets
`404 Voice clone not found`; nothing is written and the owner stays. On local engines (Miso, XTTS and Qwen), the check
runs under the clone's write lock, and synthesis in an owned clone's voice (`/synthesise`, `/synthesise/stream`) needs
the owner's bearer too; anyone else gets the `422` of a missing clone. A Wyoming bridge that offers an owned clone needs
its owner's token (`ARGUS_ECHO_WYOMING_XTTS_TOKEN`, `ARGUS_ECHO_WYOMING_MISO_TOKEN` or `ARGUS_ECHO_WYOMING_QWEN_TOKEN` in compose).
Grok keeps no clone archive: it records the consumer that made each voice through `/clone-voice` in
`GROK_DATA_DIR/owners.json`, enforces owner-only `DELETE /clones/{voice_id}` (`404` to every other caller), and xAI
assigns every new voice its own id so Grok's `/clone-voice` never overwrites an existing one.

The policy for **unowned** clones (`owner` missing or `null`) differs by engine kind:

- **Local engines (Miso, XTTS and Qwen):** an unowned clone (made before owners were recorded, or under
  `ARGUS_ECHO_CLONE_INSECURE=1`) is open to every caller, and re-creating or importing it records the caller as its
  owner. That is deliberate: such a clone has nobody to ask, so the first consumer to re-create it adopts it.
- **Hosted engine (Grok):** an unowned voice (for example one made in the xAI console) is closed to every consumer on
  `DELETE /clones/{voice_id}` (`404`), because xAI's delete cannot be undone and a lost `owners.json` would otherwise
  open every voice the team has.

Unchanged for now: `GET /clones` lists every clone, and Grok synthesis takes any `voice_clone_id`. A per-user login
(argus-cortex#327) revisits these.

## Speech to text

The `stt` contract, served by the **whisper** engine (published on `8144`). Its Python statement is
[src/argus_echo/contract/stt.py](../src/argus_echo/contract/stt.py). An engine names what it serves in
`GET /health` as `capabilities` (`["stt"]` here); `argus-echo check` runs only the
matching checks, falling back to `tts` for an engine that names none ([Health](#health-and-lifecycle)). Model choice and settings: [whisper.md](whisper.md). A Wyoming
client (Home Assistant) reaches it through the `wyoming-whisper` bridge, which posts each utterance to
`/transcribe` ([voice-cloning.md#home-assistant](voice-cloning.md#home-assistant)).

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/transcribe` | One clip in, one transcript out |
| POST | `/transcriptions` | agent-composer's JSON route: a URL or base64 clip in, composer's transcript shape out |
| WS | `/transcribe/stream` | Live PCM in, partial and final transcripts out |
| GET | `/health` | `ResidentHealth` and `ServiceHealth`, plus `engine`, `model`, `revision` (the model's), `device`, `streams` |
| POST | `/admin/{evict,unload,wake}` | As above; evict moves the weights to host RAM |

**Retention.** The whisper engine stores no transcribed audio and no transcript. `/transcribe`, `/transcriptions`
and `/transcribe/stream` keep the clip in memory for the request (the stream, for the open utterance) and drop it
when the answer is sent. Logs name the failure, never the audio or the text. The one write to disk is MP4/M4A/MOV
decode: those bytes go to a private temporary file (0600, in a 0700 directory) that is deleted afterwards, including
when ffmpeg fails. There is no setting that turns storage on. The Wyoming ASR bridge likewise buffers one utterance
in memory and posts it to `/transcribe`.

### `POST /transcribe`

`multipart/form-data`:

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `audio` | file | required | WAV or FLAC (sniffed from the magic bytes), read directly by `open_audio` when 1 or 2 channels (averaged) at one of 8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200 or 96000 Hz; or any audio (including a WAV or FLAC `open_audio` refuses, such as 12 kHz) that ffmpeg can demux with a format in `ARGUS_ECHO_WHISPER_INPUT_FORMATS` (a browser's webm/opus recording, mp3, ogg, m4a, ...; `none` accepts `open_audio` WAV/FLAC only), resampled to 16 kHz mono |
| `language` | string | detected | ISO 639-1 (`en`). A region suffix is dropped (`en-US` → `en`). An unknown code is `422`. Also accepted as a query parameter (`?language=en`, as agent-composer's sidecar took it); the form field wins |
| `word_timestamps` | bool | `false` | Adds `words` to every segment |

The upload is read through argus-cortex's `read_upload`, so the byte cap (`ARGUS_ECHO_WHISPER_MAX_UPLOAD_MB`, default 50) holds
first. WAV and FLAC then go through `open_audio`, which checks channels, rate and duration (`ARGUS_ECHO_WHISPER_MAX_SECONDS`,
default 600) before a sample is decoded; one `open_audio` refuses (a rate outside the list above, such as 12 kHz) goes
to ffmpeg as well unless `ARGUS_ECHO_WHISPER_INPUT_FORMATS=none`. Other formats go through ffmpeg too, exactly as on `/transcriptions`
(below):
it reads only the audio (a pipe, or a private temp file for MP4/M4A), may use only a demuxer in `ARGUS_ECHO_WHISPER_INPUT_FORMATS`
(`none`: WAV/FLAC only), and stops past `ARGUS_ECHO_WHISPER_MAX_SECONDS` (`413`). Undecodable audio is `400`. At most
`ARGUS_ECHO_WHISPER_MAX_DECODES` requests (default 2, shared with `/transcriptions`) decode at once; the rest wait up to
`ARGUS_ECHO_WHISPER_QUEUE_TIMEOUT_S`, then get `503`. Nothing is stored.

```json
{
  "text": "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
  "language": "en",
  "language_probability": 0.96,
  "duration": 11.0,
  "segments": [
    {"start": 0.0, "end": 10.38, "text": "And so, my fellow Americans, ...",
     "words": [{"start": 0.0, "end": 0.24, "word": " And", "probability": 0.9}]}
  ]
}
```

`language_probability` is null when the language was given. `words` is present only with `word_timestamps`. `text`
is empty for silence. Times are seconds from the start of the clip.

| Status | When |
| --- | --- |
| `400` | Undecodable audio, or a format not in `ARGUS_ECHO_WHISPER_INPUT_FORMATS` (when `none`: not WAV or FLAC, too many channels, or a rate outside the list) |
| `413` | Over the byte cap or the duration cap |
| `422` | Unknown `language` |
| `503` | Loading, out of GPU memory, or every transcription or decode slot busy for `ARGUS_ECHO_WHISPER_QUEUE_TIMEOUT_S` (default 30); with `Retry-After` |

Transcriptions run one at a time (`ARGUS_ECHO_WHISPER_CONCURRENCY`); later requests queue for up to `ARGUS_ECHO_WHISPER_QUEUE_TIMEOUT_S`.
Whisper writes numbers as digits (`7.30`, `12%`): normalise both sides before scoring a transcript against a script.

### `POST /transcriptions`

Transcription from a URL or base64, imported from agent-composer's whisper sidecar as `voice-stack/` retires
(smk762/agent-composer#81). For a clip the caller already holds, `/transcribe` (multipart) is simpler. JSON body
(unknown fields are ignored, nulls are fine):

| Field | Type | Notes |
| --- | --- | --- |
| `audio_url` | string | An `http`/`https` URL the engine downloads (rules below) |
| `audio_base64` | string | The audio as standard base64; a `data:...;base64,` prefix is accepted |
| `language` | string | As on `/transcribe`: ISO 639-1, a region suffix dropped, detected when absent; unknown is `422` |

Exactly one of `audio_url` and `audio_base64`: both is `422`, neither `400`.

```json
{"text": "And so, my fellow Americans, ...", "language": "en", "duration_seconds": 11.0, "confidence": 0.96}
```

`confidence` is Whisper's language-detection probability (`1.0` when `language` was given), as composer reported it;
it says nothing about the transcript. No segments or word times: use `/transcribe` for those.

The audio gets the same caps as a `/transcribe` upload before anything is decoded: the request body is capped at the
base64 size of `ARGUS_ECHO_WHISPER_MAX_UPLOAD_MB`, the base64 length is checked before decoding, and the decoded bytes, the
download, the format and the duration (`ARGUS_ECHO_WHISPER_MAX_SECONDS`) are checked as on `/transcribe`. At most
`ARGUS_ECHO_WHISPER_MAX_DECODES` requests (default 2) fetch and decode at once; the rest wait up to `ARGUS_ECHO_WHISPER_QUEUE_TIMEOUT_S`, then get
`503`. WAV and FLAC go through argus-cortex's `open_audio`; one it refuses (a sample rate outside the list under `/transcribe`,
such as 12 kHz) goes to ffmpeg as well, unless `ARGUS_ECHO_WHISPER_INPUT_FORMATS=none`. Anything else is decoded by the
ffmpeg CLI (in the image): the bytes go in on a pipe, and `-protocol_whitelist pipe` stops anything inside them (a
playlist, a reference) from opening a file or the network. MP4/M4A/MOV is the exception, because its index often
comes after the audio (ffmpeg's and most recorders' default without faststart) and the demuxer must seek back to it,
which a pipe can't do: those bytes are written to a private temporary file (0600, in a 0700 directory, deleted
afterwards) that ffmpeg opens with `-protocol_whitelist file` and `-enable_drefs 0`, so an MP4's external data
references are never followed. `-format_whitelist` allows only the demuxers in `ARGUS_ECHO_WHISPER_INPUT_FORMATS` (plain audio
containers by default: WAV, MP3, Ogg/Opus, FLAC, WebM/Matroska, MP4/M4A, AAC, AIFF, CAF, AMR, AU; no playlists),
and output stops just past `ARGUS_ECHO_WHISPER_MAX_SECONDS`. `ARGUS_ECHO_WHISPER_INPUT_FORMATS=none` accepts WAV and FLAC only. Nothing is stored.

Unlike `/transcribe`, it runs faster-whisper's Silero VAD filter, which drops silence before Whisper runs
(`ARGUS_ECHO_WHISPER_VAD_FILTER`, default `1`), as composer's sidecar did: Whisper is prone to inventing text for silence, and
audio fetched from a URL is often unedited.
`/transcribe` keeps it off so its segment times cover the whole clip; set `ARGUS_ECHO_WHISPER_VAD_FILTER=0` for the same here.

`audio_url` is fetched with argus-cortex's `afetch`:

- `http` and `https` only, and no `user:password@`.
- Every address the host resolves to must be public: loopback, private, link-local (cloud metadata), CGNAT,
  multicast, reserved and unspecified addresses are refused, IPv4 inside IPv6 included, unless the host (`host` or
  `host:port`) is in `ARGUS_ECHO_WHISPER_AUDIO_URL_ALLOWED_HOSTS` (e.g. `minio:9000`).
- The connection is pinned to the address that was checked (`Host` and TLS SNI keep the name), so a DNS rebind
  between the check and the connect can't move it.
- Redirects are not followed (`ARGUS_ECHO_WHISPER_AUDIO_URL_MAX_REDIRECTS`, default `0`); when they are, every hop is checked again.
- The body is capped at `ARGUS_ECHO_WHISPER_MAX_UPLOAD_MB` as it streams (a larger `Content-Length` is refused before reading), and
  the whole fetch at `ARGUS_ECHO_WHISPER_DOWNLOAD_TIMEOUT` seconds (default 30). Environment proxies are ignored.

A refused URL answers `{"error": "audio_url is not an allowed http(s) URL"}` (`400`) and a failed download (refused
connection, timeout, redirect, a non-200 answer) `{"error": "Could not download audio_url"}` (`502`), whatever the
reason; the reason is logged, never the resolved address.

| Status | When |
| --- | --- |
| `400` | Neither field, bad base64, a refused `audio_url`, undecodable audio, or a format not in `ARGUS_ECHO_WHISPER_INPUT_FORMATS` (when `none`: not WAV or FLAC, too many channels, or a rate outside the list) |
| `413` | Body, download, decoded bytes or duration over its cap |
| `422` | Both fields, a body that isn't the JSON object above, or an unknown `language` |
| `502` | `audio_url` could not be downloaded |
| `503` | As `/transcribe`, with `Retry-After` |

Errors are `{"error": "..."}` as on every echo route; composer's were FastAPI's `{"detail": "..."}`.

### `WS /transcribe/stream`

For live speech. The server cuts the stream into utterances with voice activity detection (Silero VAD, the
model faster-whisper ships, on the CPU) and transcribes each one.

1. The server sends `{"type": "ready", "sample_rate": 16000, "audio_format": "pcm_s16le", "channels": 1,
   "min_silence_ms": 600, "max_utterance_s": 30}`.
2. The client may send `{"type": "start", "language": "en", "word_timestamps": false}` before any audio.
3. The client sends audio as binary frames: 16 kHz mono little-endian int16, at most 1 MiB a frame, split
   anywhere (an odd byte is carried to the next frame).
4. While an utterance is open the server sends `{"type": "partial", "start", "text"}` every
   `ARGUS_ECHO_WHISPER_STREAM_PARTIAL_S` (default 1.0) seconds of speech; each replaces the last.
5. After `ARGUS_ECHO_WHISPER_STREAM_MIN_SILENCE_MS` of silence (default 600), or `ARGUS_ECHO_WHISPER_STREAM_MAX_UTTERANCE_S` of speech (default
   30), it sends `{"type": "final", "start", "end", ...}` with the `POST /transcribe` fields. Every time is seconds
   from the start of the stream; an utterance starts 200 ms before the detected onset, and `end` includes the
   silence that closed it.
6. `{"type": "end"}` flushes the open utterance (its final) and closes the socket.

A bad control message, a bad `language` or an oversized frame gets `{"type": "error", "error"}` and a close.
At most `ARGUS_ECHO_WHISPER_STREAM_MAX_SESSIONS` (default 4) streams are open at once; the next gets an error and close code
`1013`. The model lease is held per transcription, not per stream, so an idle stream does not keep the model on
the GPU. Silence alone loads nothing. Nothing is stored.

`/transcribe`, `/transcriptions` and `/transcribe/stream` take the optional caller bearer `ARGUS_ECHO_API_TOKEN` on the
same rule as TTS synthesis ([Security](#security)): open on a loopback bind while the token is unset, required
when the bind is not loopback. `/transcriptions` makes the engine fetch URLs: its SSRF policy keeps it off private
addresses, but anyone who can reach an open port can make it download from the internet.
