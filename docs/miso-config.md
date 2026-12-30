# Miso TTS configuration

Every setting is an environment variable read once at startup by
[engines/miso/miso_server.py](../engines/miso/miso_server.py). Durations are in seconds
unless the name ends in `_MS`.

## Model and server

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_MODEL` | `MisoLabs/MisoTTS` | Hugging Face repo id or local path passed to `load_miso_8b` |
| `ARGUS_ECHO_MISO_DEVICE` | `cuda` | `cuda` (or `cuda:N`) or `cpu` |
| `MISO_PORT` | `8034` standalone, `8140` under compose (see below) | Standalone: listen port when started with `python miso_server.py`, also used in the fallback `audio_url`. Under compose: the host port published for the container's `8031`. The container itself sets `MISO_PORT=8031`, so a fallback `audio_url` built inside the container names `8031`, not the published host port; compose sets `ARGUS_ECHO_MISO_PUBLIC_URL` so clients get `http://localhost:<published>` |
| `ARGUS_ECHO_MISO_PRELOAD` | `0` | `1` loads the model at startup; otherwise the first request loads it |

`MISO_PORT` means two different things by mode, so the defaults differ:

| Mode | Listens on | `MISO_PORT` default | Clients reach Miso at |
| --- | --- | --- | --- |
| Standalone (`python miso_server.py`) | `MISO_PORT` | `8034` | `http://<host>:8034` |
| Docker Compose | `8031` in the container, always | `8140` (host side) | `http://<host>:8140`; on the compose network, `http://miso:8031` |

Under Docker Compose the container always listens on `8031`. `compose.yaml`
publishes it as `${ECHO_BIND:-127.0.0.1}:${MISO_PORT:-8140}`, so on the host
`MISO_PORT` is the published port and `ECHO_BIND` the address it listens on. Because the server cannot see the
published address, set `ARGUS_ECHO_MISO_PUBLIC_URL` (see [Storage](#storage)). For the same reason the
`ARGUS_ADMIN_INSECURE` opt-out (see [Admin](#admin)) cannot check `ECHO_BIND`: it reads `ARGUS_PUBLISHED_BIND`
instead, which compose never sets and which describes a server started by hand. So the opt-out never applies
under compose, whatever `ECHO_BIND` is: set `ARGUS_ADMIN_TOKEN` there.

[engines/miso/generator.py](../engines/miso/generator.py) reads a few more:

| Variable | Default | Effect |
| --- | --- | --- |
| `MISO_TTS_TOKENIZER` | `unsloth/Llama-3.2-1B` | Hugging Face repo for the Llama 3.2 text tokenizer. The default is an ungated mirror; `meta-llama/Llama-3.2-1B` works if you have access |
| `MISO_TTS_TOKENIZER_REVISION` | `9535bd9b1d1dea6acafbdc4813b728796aeb28da` | Hub commit for the default tokenizer. Override together with `MISO_TTS_TOKENIZER` when you point at another repo |
| `HF_HUB_ETAG_TIMEOUT`, `HF_HUB_DOWNLOAD_TIMEOUT` | `60` | Hugging Face Hub timeouts; set only if not already set |

The Hugging Face library's own variables (`HF_TOKEN`, `HF_HOME`) apply as usual.

## Sampling

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_TEMPERATURE` | `0.9` | Default temperature, clamped to 0.1–1.5 |
| `ARGUS_ECHO_MISO_TOPK` | `50` | Default top-k, clamped to 1–200 |
| `ARGUS_ECHO_MISO_DEFAULT_SPEAKER` | `0` | Integer speaker for requests with no `speaker` or clone, and for new clones |
| `ARGUS_ECHO_MISO_NUM_SPEAKERS` | `2` | How many ids `GET /speakers` lists |

Per request, `temperature` and `topk` override these; a clone's `meta.json`
can set them per voice. Order: request, then `meta.json`, then these defaults.

## Length budget

A generation may produce at most
`min(ARGUS_ECHO_MISO_MAX_AUDIO_MS, (ARGUS_ECHO_MISO_LENGTH_PAD_S + words / ARGUS_ECHO_MISO_MIN_WORDS_PER_S) × 1000)` ms.
This stops a short sentence that misses its end-of-speech token from rambling
on for the full 30 s.

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_MAX_AUDIO_MS` | `30000` | Hard ceiling per utterance |
| `ARGUS_ECHO_MISO_MIN_WORDS_PER_S` | `1.6` | Slowest reading rate allowed for. Lower it if slow voices get cut off. `0` or less disables the word-based budget (always `ARGUS_ECHO_MISO_MAX_AUDIO_MS`) |
| `ARGUS_ECHO_MISO_LENGTH_PAD_S` | `1.5` | Fixed seconds added to the budget |

## Fades

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_FADE_IN_MS` | `5` | Fade-in at the start of each utterance. `0` = off |
| `ARGUS_ECHO_MISO_FADE_OUT_MS` | `30` | Fade-out at the end. `0` = off. The stream holds this much back from each chunk until the next chunk or the end |

## Streaming

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_STREAM_FIRST_FRAMES` | `5` | Frames (80 ms each) decoded before the first chunk is sent. Lower means faster first byte |
| `ARGUS_ECHO_MISO_STREAM_DECODE_FRAMES` | `12` | Frames per later chunk. Higher means less decode overhead |

## Request context

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_CONTEXT_MAX_SEGMENTS` | `2` | Most `context` segments a request may send |
| `ARGUS_ECHO_MISO_CONTEXT_MAX_SECONDS` | `20` | Most context audio, per segment and in total |

## Voice cloning

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_REF_MAX_SECONDS` | `20` | Reference audio kept per clone after preprocessing |
| `ARGUS_ECHO_MISO_MAX_CLIP_MB` | `50` | Largest single clip `/clone-voice` and `/analyze-clips` accept; a larger one is `413` |
| `ARGUS_ECHO_MISO_MAX_ARCHIVE_MB` | `64` | Largest zip `/clones/import` accepts; a larger one is `413` |
| `ARGUS_ECHO_MISO_MAX_CLIPS` | `10` | Most clips one `/clone-voice` or `/analyze-clips` request takes; more is `422`. The whole upload body is capped at `ARGUS_ECHO_MISO_MAX_CLIPS` × `ARGUS_ECHO_MISO_MAX_CLIP_MB` (or `ARGUS_ECHO_MISO_MAX_ARCHIVE_MB` for `/clones/import`) plus 1 MB, and is refused with `413` before it is written to disk |
| `ARGUS_ECHO_MISO_PREPROCESS` | `1` | `1` trims silence and non-speech from each clip with VAD. `0` skips the trim; the high-pass, length cap and loudness normalisation always run |
| `ARGUS_ECHO_MISO_STT_URL` | empty | Echo's speech-to-text engine (the whisper engine, e.g. `http://whisper:8031`). `/clone-voice` with an empty `reference_text` sends each clip to its `POST /transcribe` only when this is set (or an old name is: `MISO_STT_URL`, or `MISO_WHISPER_URL` while that is blank everywhere); a failure refuses the clone (`502`/`503`/`504`). An empty value does not fall through to the suite-wide `ARGUS_WHISPER_URL`: that would upload reference clips without an explicit opt-in. None set: such clones have no transcript and clone quality drops. `off` keeps it off. `/health` reports `stt_enabled`, `stt_source` and `stt_suite_whisper_ignored`. A value that is not an absolute `http(s)` URL stops the server at startup, naming the variable. Env only, never a request field |
| `ARGUS_ECHO_MISO_STT_TOKEN` | empty | Bearer for that engine. Empty: no token is sent; `ARGUS_ECHO_API_TOKEN` is not used in its place. If the whisper engine has `ARGUS_ECHO_API_TOKEN` set, put that value here, or it answers `401` and the clone is refused with `502`. Over plain `http` to a host beyond loopback it is sent only when `ARGUS_PLAIN_HTTP_KEY_HOSTS` lists the host |
| `ARGUS_ECHO_MISO_STT_TIMEOUT_S` | `60` | Timeout for each clip's transcription request |
| `ARGUS_ECHO_MISO_ANALYZE_THRESHOLD` | `60` | `/analyze-clips` score at or above which a clip is `recommended` |

## Admin

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ADMIN_TOKEN` | empty | `/admin/*` needs `Authorization: Bearer <token>` (else `401`). While it is empty the routes answer `503` |
| `UVICORN_HOST` | `0.0.0.0` in the image | The address the server listens on. Unset (a server started by hand with `python miso_server.py`), it is `127.0.0.1`: set it to serve other machines, with `ARGUS_ECHO_API_TOKEN` configured |
| `ARGUS_ADMIN_INSECURE` | empty | Exactly `1` opens `/admin/*` while `ARGUS_ADMIN_TOKEN` is empty, only on a server listening on loopback (`UVICORN_HOST=127.0.0.1`) with `ARGUS_PUBLISHED_BIND` loopback. `ARGUS_PUBLISHED_BIND` is argus-cortex's name for the address you publish a hand-started server on; it is not compose's `ECHO_BIND`, which the guard never reads. Compose passes neither variable and the container listens on every interface, so the opt-out never applies in a container, whatever `ECHO_BIND` is |

## Idle lifecycle

The model moves between `unloaded`, `cpu` and `gpu`. After each request:

1. After `ARGUS_ECHO_MISO_KEEP_ALIVE_GPU` idle seconds on the GPU, it leaves the GPU.
2. If `ARGUS_ECHO_MISO_KEEP_ALIVE_CPU` is above 0 it waits that long on CPU, then unloads.
   If it is 0 it unloads straight away.

The next request reloads (or promotes) it, which adds the load time to that request.

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_KEEP_ALIVE_GPU` | `300` | Idle seconds on the GPU. `-1` = never leave the GPU. `0` = leave right after every request (each request then pays a full reload) |
| `ARGUS_ECHO_MISO_KEEP_ALIVE_CPU` | `0` | Idle seconds parked on CPU before unloading. `0` = skip the CPU stage (the 8B model holds about 17 GB of RAM on CPU). `-1` = stay on CPU for ever |
| `ARGUS_ECHO_MISO_OOM_RETRY_AFTER_S` | `30` | `Retry-After` on a 503 caused by a CUDA OOM. A failed load keeps no partial copy in memory, so a retry starts clean |

With `ARGUS_ECHO_MISO_DEVICE=cpu` the model is always on CPU. If either keep-alive is `-1`,
or any other negative value, it never unloads: a negative value is never added to
the other. With both at `0` or more its idle time before unloading is the two
values added together, so `ARGUS_ECHO_MISO_KEEP_ALIVE_CPU=0` unloads it `ARGUS_ECHO_MISO_KEEP_ALIVE_GPU`
seconds after the last request, with no separate CPU stage.

## GPU lock and watchdog

One generation holds the GPU at a time.

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_LOCK_WAIT_S` | `120` | How long a request waits for the GPU before a 503 busy. `0` = wait for ever |
| `ARGUS_ECHO_MISO_GEN_TIMEOUT_PAD_S` | `30` | A generation is abandoned after `PAD + FACTOR × audio budget (s)`. With the defaults and a 30 s budget that is 210 s |
| `ARGUS_ECHO_MISO_GEN_TIMEOUT_FACTOR` | `6` | See above |
| `ARGUS_ECHO_MISO_STREAM_STALL_S` | `30` | A stream whose client reads nothing for this long is stopped and the GPU released |
| `ARGUS_ECHO_MISO_STREAM_CHUNK_TIMEOUT_S` | `60` | A stream that gets no new audio for this long is ended |
| `ARGUS_ECHO_MISO_STUCK_AFTER_S` | `0` (auto) | Lock held longer than this marks the server stuck: `/health` returns 503 `"stuck"`. `0` means the longest possible generation + `ARGUS_ECHO_MISO_STREAM_STALL_S` + 60 (300 s with defaults) |
| `ARGUS_ECHO_MISO_STUCK_EXIT` | `1` | `1` exits the process (code 70) when stuck, so `restart: unless-stopped` or a supervisor starts a fresh one. A thread stuck inside the model cannot be stopped any other way |

## Storage

| Variable | Default | Effect |
| --- | --- | --- |
| `ARGUS_ECHO_MISO_STORAGE_BACKEND` | `local` | `local` or `s3` |
| `MISO_DATA_DIR` | `./miso-data` | Local backend root (relative to the working directory) |
| `ARGUS_ECHO_MISO_PUBLIC_URL` | empty | Base URL put in `audio_url` for the local backend, for example the engine's https front (`https://<service>.smk.dog`-style). **Set this** whenever clients are on another machine or the server runs in a container |
| `ARGUS_ECHO_MISO_PUBLIC_HOST` | empty | Host only (no scheme or port; use `ARGUS_ECHO_MISO_PUBLIC_URL` for a full URL) used if `ARGUS_ECHO_MISO_PUBLIC_URL` is empty: `http://<host>:<MISO_PORT>` (standalone; under compose `ARGUS_ECHO_MISO_PUBLIC_URL` is set for you, see above). Passing `host:port` or a URL is refused. If both are empty, a server bound to a specific address uses that address; a wildcard bind uses the IP its hostname resolves to, unless that IP is loopback (Debian's `127.0.1.1`), in which case it falls back to `127.0.0.1` |

S3 backend (`ARGUS_ECHO_MISO_STORAGE_BACKEND=s3`). The endpoint, bucket and public URL
default to a MinIO on `localhost`, which suits a quick local test only. The
credentials have no default: the server refuses to start without both.
**Set all five** for anything else:

| Variable | Default | Effect |
| --- | --- | --- |
| `S3_ENDPOINT_URL` | `http://localhost:9000` | S3 API endpoint |
| `S3_ACCESS_KEY_ID` | none, required | Access key. Use a key scoped to the bucket, not the store's root account |
| `S3_SECRET_ACCESS_KEY` | none, required | Secret key |
| `S3_BUCKET_NAME` | `voice` | Bucket (must exist) |
| `S3_PUBLIC_URL` | `<S3_ENDPOINT_URL>/<S3_BUCKET_NAME>` | Public base for returned `audio_url`s: `<S3_PUBLIC_URL>/<key>`. Only `generated/voice/` must be readable there; keep `voice_clones/` private (see below). Set it when clients reach the store by another address than the engine does. Must be an http(s) URL, or the engine refuses to start |

Both backends use the same keys: `generated/voice/<uuid>.wav` for synthesis
output and `voice_clones/<companion_id>/{prompt.safetensors,meta.json}` for clones.
Generated WAVs are never deleted by the server.

Make only `generated/voice/` public. Clone objects are a speaker's voice identity
(the prompt holds the reference audio and transcript) and must never be readable without auth: the
engine never puts them in a URL and serves them only through the authenticated
`/clones/{id}/download`, so give anonymous readers no access to `voice_clones/`. A bucket
policy that does this (MinIO and AWS S3 alike; replace `voice` with `S3_BUCKET_NAME`):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {"AWS": ["*"]},
      "Action": ["s3:GetObject"],
      "Resource": ["arn:aws:s3:::voice/generated/voice/*"]
    }
  ]
}
```

With MinIO's client: `mc anonymous set download <alias>/voice/generated/voice`. Never
`mc anonymous set download <alias>/voice` (the whole bucket), and never put clones behind
`S3_PUBLIC_URL`.
