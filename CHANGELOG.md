# Changelog

## [Unreleased]

### Changed

- **XTTS is held to the root ruff rules** (check and format), like whisper, wyoming, grok and qwen (#8).

### Security

- The Wyoming bridges listen on `127.0.0.1` by default, not on every address. Wyoming has no authentication, so any host
  that reached a bridge started by hand could use the engine with the bridge's token. **Migration:** a bridge started by
  hand that other hosts use, or a container started without echo's `compose.yaml`, needs
  `ARGUS_ECHO_WYOMING_URI=tcp://0.0.0.0:10200` (`10300` for speech to text); firewall the port. Echo's `compose.yaml` sets
  it, so update that file together with the image. Its ports are still published on `WYOMING_BIND`, loopback by default.
- Miso no longer sends `ARGUS_ECHO_API_TOKEN` to the speech-to-text engine in `ARGUS_ECHO_MISO_STT_URL`. That token opens
  echo's own write routes, and the engine can be on any host. Only `ARGUS_ECHO_MISO_STT_TOKEN` is sent; unset, no token is.
  **Migration:** if that engine needs a token, as whisper does when `ARGUS_ECHO_API_TOKEN` is set, set
  `ARGUS_ECHO_MISO_STT_TOKEN`. Until then `/clone-voice` without a `reference_text` answers `502`.

## [0.7.0] - 2026-12-30

Only Miso changes; the other engines are as in 0.6.0.

**Before upgrading Miso:**

1. If you turned off `MISO_PREPROCESS` or `MISO_STUCK_EXIT` by leaving it blank, set `0`. Blank now means the default.
2. If `MISO_TTS_TOKENIZER` names a tokenizer of your own, check that it has `tokenizer.json` and
   `tokenizer_config.json`. The default has both.

The old setting names still work; rename them when it suits.

### Changed

- Miso's settings are named `ARGUS_ECHO_MISO_<NAME>` (smk762/argus-cortex#409), the last of echo's to move. The old
  `MISO_<NAME>` still works and logs a warning; the new name wins when both are set. Compose passes both, so an older image
  still gets its settings; a new one logs that it ignores each old one. `off` in `ARGUS_ECHO_MISO_STT_URL` or
  `MISO_STT_URL` still refuses to send reference clips anywhere, even while `MISO_WHISPER_URL` is set. `stt_source` in
  `/health` names the variable that opted in, so it can now be the new name. `MISO_PORT`, `MISO_DATA_DIR`,
  `MISO_NO_CUDA_GRAPH`, `MISO_S3_*` and `MISO_TTS_TOKENIZER*` keep their names.
- Miso starts with the default, and logs a warning, when a number setting isn't a number; it used to stop at startup, and
  still does for `ARGUS_ECHO_MISO_NUM_SPEAKERS`. A blank setting now means the default: a blank `MISO_PREPROCESS` or
  `MISO_STUCK_EXIT` used to turn it off; use `0`.

### Security

- Miso's image has pyarrow 27.0.0. 24.0.0 bundles a Brotli decoder that can write out of bounds. pyarrow comes in through
  torchtune's `datasets`; Miso's own code doesn't use it.
- Miso no longer installs transformers. Versions before 5.25.0 have a flaw in its `serve` command, which Miso never ran;
  Miso used the package only to load its text tokenizer, and now does that with `tokenizers`. The token ids are the
  same. `/health` lists `tokenizers` in place of `transformers` under `image.runtime`. **Migration:** a tokenizer of your
  own in `MISO_TTS_TOKENIZER` needs `tokenizer.json` and `tokenizer_config.json`; the default has both.

## [0.6.0] - 2026-12-30

**Before upgrading** (each item is explained below; coming from 0.4.0 or older, follow the 0.5.0 list first):

1. A Wyoming bridge run by hand that listens beyond loopback needs its own token, `ARGUS_ECHO_WYOMING_TTS_TOKEN` or
   `ARGUS_ECHO_WYOMING_ASR_TOKEN`. It no longer sends `ARGUS_ECHO_API_TOKEN`. Bridges run by compose are unchanged.
2. If Grok reaches xAI through a plain-http proxy on another host, use https or name the host in
   `ARGUS_PLAIN_HTTP_KEY_HOSTS`. Synthesis answers `503` until then.
3. If you turned off an XTTS preprocessing step, `STT_VAD_FILTER` or `STT_INPUT_FORMATS` by leaving it blank, set `0`
   (`none` for the formats). Blank now means the default.
4. If `MISO_PUBLIC_HOST` holds a port or a URL, move it to `MISO_PUBLIC_URL`. Miso won't start with it.
5. With `ARGUS_ECHO_REQUIRE_CONSENT` set, add a `consent_id` to the `meta.json` of any older clone backup before
   importing it.

The old setting names still work; rename them when it suits.

### Changed

- argus-cortex 0.28. The engines use its `consumer_bearer`, `api_token` and `consent_id_from` in place of their own copies
  of the clone route guard, the caller token gate and the consent check (#401). Who gets in is the same. Refusing a clone
  with no consent id now says "a consent_id is required while ARGUS_ECHO_REQUIRE_CONSENT is set". The development
  opt-outs also read `ARGUS_PUBLISHED_BIND` from the suite file while the server runs, not only from its environment.
- **Logs:** cortex reports two things the engines logged as events, as plain text: that writes are open because no
  `ARGUS_ECHO_API_TOKEN` is set on a loopback bind (was `caller_token_unset`), and, on whisper and Grok, a setting that
  isn't a number (was `setting_not_a_number`). The clone route events are unchanged.
- The Wyoming bridges' settings are named `ARGUS_ECHO_WYOMING_<NAME>` (smk762/argus-cortex#409). The old names still work
  and log a warning. In `.env` that is the prefix: `WYOMING_XTTS_TOKEN` is `ARGUS_ECHO_WYOMING_XTTS_TOKEN`. For a bridge
  run by hand, `TTS_URL` (or `XTTS_URL`), `TTS_TOKEN` and `XTTS_DEFAULT_SPEAKER` are `ARGUS_ECHO_WYOMING_TTS_URL`,
  `..._TTS_TOKEN` and `..._TTS_DEFAULT_SPEAKER`; `STT_URL` and `STT_TOKEN` are `ARGUS_ECHO_WYOMING_ASR_URL` and
  `..._ASR_TOKEN`; `WYOMING_*` gains the prefix. The new name wins when both are set, and is also read from the suite file.
  The old names without `WYOMING_` are still read from the environment only. Compose passes both names, so an
  older image still gets its settings; a new one logs that it ignores each old one. `WYOMING_BIND` and the ports keep
  their names. A timeout that isn't a number now logs a warning and means the default, and so does a blank setting.
- XTTS's settings are named `ARGUS_ECHO_XTTS_<NAME>` and Qwen's `ARGUS_ECHO_QWEN_<NAME>` (smk762/argus-cortex#409). The
  old names still work and log a warning: `XTTS_<NAME>`, and for Qwen `QWEN_<NAME>` in `.env` and `TTS_<NAME>` in the
  engine's environment or the suite file. The new name wins when both are set. Compose passes both, so an older image
  still gets its settings; a new one logs that it ignores each old one. The ports, `XTTS_MODEL`, `XTTS_WEIGHTS_DIR`,
  `XTTS_CHECKPOINT_ROOT`, `QWEN_TAG`, `QWEN_MODEL_SIZE` / `TTS_MODEL_SIZE`, `TTS_MODEL_REVISION_*` and
  `QWEN_CHECKPOINT_ROOT` / `TTS_CHECKPOINT_ROOT` keep their names.
- XTTS and Qwen start with the default, and log a warning, when a number setting isn't a number; they used to stop at
  startup. A blank setting now means the default: a blank `XTTS_PREPROCESS`, `XTTS_PREPROCESS_VAD` or
  `XTTS_PREPROCESS_DENOISE` used to turn that step off; use `0`.
- Grok's settings are named `ARGUS_ECHO_GROK_<NAME>` (smk762/argus-cortex#409). The old `GROK_<NAME>` still works and logs
  a warning; the new name wins when both are set. Compose passes both, so an older image still gets its settings; a new
  one logs that it ignores each `GROK_*`. `GROK_PORT` and `GROK_DATA_DIR` keep their names. A blank `GROK_API_BASE` or
  `GROK_PUBLIC_URL` now means the default.
- Whisper's settings are named `ARGUS_ECHO_WHISPER_<NAME>` (smk762/argus-cortex#409). The old names still work and log a
  warning: `WHISPER_<NAME>` in `.env`, `STT_<NAME>` in the engine's environment or the suite file. The new name wins when
  both are set. Compose passes both, so an older image still gets its settings; a new one logs that it ignores each
  `STT_*`. `WHISPER_PORT` and `STT_MODEL*` keep their names. A blank `STT_VAD_FILTER` or `STT_INPUT_FORMATS` now means
  the default; use `0` or `none` to turn them off.
- argus-cortex 0.27. The engines use its `get_float`, `UnreadyHealth`, `safetensors_metadata`, `read_member`, `slug_id`,
  `time_stretch` and S3 helpers in place of their own copies (#401). What clients see is the same, except the wording of
  three `422` errors from `/clones/import`: an oversized archive member is now "larger than N bytes", one that isn't
  stored or deflated "uses an unsupported zip compression method", and a corrupt or encrypted one says "cannot read ...
  from archive".
- Miso refuses to start when `MISO_PUBLIC_HOST` holds a port or a URL. It built an `audio_url` nobody could fetch.
  **Migration:** put the full URL in `MISO_PUBLIC_URL`.
- `argus-echo check --speak` adds `unverified` where a stream's `X-Echo-Watermark` is `unknown`.
- `migrate_clones.py` (Miso, XTTS, Qwen) prints both dates, and the file it takes as the clone, for each clone stored in
  both formats. `--dry-run` does too.

### Fixed

- `migrate_clones.py` on Qwen and Miso makes a `prompt.safetensors` the server can't read again from the pickle, as on
  XTTS. It failed on every run.
- `migrate_clones.py` no longer leaves a `prompt.safetensors` that didn't read back, or puts back an older clone, where
  the next run would take it as the newer one and delete the pickle.
- `migrate_clones.py` takes a `prompt.safetensors` for unreadable only when the file is at fault. Running out of memory
  while reading a good, newer one replaced it with the old pickle. The clone is now reported and both files are left.
- `migrate_clones.py` reports a clone whose two files have the same date, and leaves both. It kept
  `prompt.safetensors` and deleted the pickle.
- `/clones/import` on Miso, XTTS and Qwen keeps the `consent_id` in the archive. Restoring a backup lost it.
- **`/clones/import` refuses an archive with no valid `consent_id` (`422`) while `ARGUS_ECHO_REQUIRE_CONSENT` is set**, as
  `/clone-voice` does. It was a way around the setting. **Migration:** to restore an older backup, add `consent_id` to the
  `meta.json` in its zip.
- Grok answers `503` when xAI rejects its API key, and `/health` is `degraded` until a key works. It answered `422`, as if
  the request were at fault (or `502` for a `401`), and `/health` stayed `ok`.
- Grok gives back the daily-budget characters of a request whose `200` from xAI broke before any audio arrived. A client
  that leaves early still keeps its charge.
- Grok counts the daily budget off the event loop. A slow disk, or another process holding the budget's lock, stalled
  every request, stream and `/health`.
- A Wyoming bridge run by hand no longer sends `ARGUS_ECHO_API_TOKEN` for a port other hosts can reach. Wyoming has no
  authentication, so anyone who reached the port spent the suite's caller token. **Migration:** a hand-run bridge that
  relied on it and listens beyond loopback (`WYOMING_URI` defaults to `0.0.0.0`) needs `TTS_TOKEN` or `STT_TOKEN`. This
  narrows the fallback 0.5.0 added (its Changed and Fixed entries below): it now applies only on loopback or a Unix
  socket. `WYOMING_URI` is the address a bridge listens on; `WYOMING_BIND`, loopback by default, is the host address
  compose publishes it on and does nothing for a hand-run bridge.
- Grok's `/clone-voice` records a voice's owner and consent in one step, and takes back both when either can't be stored.
  A failed consent write left an owner record for a voice it had deleted.
- Grok's `DELETE /clones/{voice_id}` can be retried when the consent record couldn't be cleared. The retry got `404`, and
  the consent record stayed. Neither route holds the records' lock while it waits for xAI.
- Grok no longer sends `XAI_API_KEY` over plain `http://` to a `GROK_API_BASE` that is not loopback. Calls to xAI answer
  `503` and `/health` is `degraded`. **Migration:** if you front xAI with a plain-http proxy, use https or name its
  host in `ARGUS_PLAIN_HTTP_KEY_HOSTS` in the suite file.
- Miso answers `500` when its clone storage can't be read. It answered `422`, "Voice clone not found", as if the voice
  were gone.
- Miso, XTTS, Qwen and Grok close the connection after refusing a duplicate or malformed `Content-Length`.
- Qwen checks again for an existing clone when it stores a new one. Two `/clone-voice` calls for one id without
  `replace` could both succeed, the second overwriting the first; the later one is now `409`.
- Grok deletes the voice it just made at xAI when recording it fails for any reason, not only a disk error.
- Qwen frees a partly loaded model when a load fails. It could stay in GPU memory until the next load.

## [0.5.0] - 2026-12-27

**Before upgrading**, in this order (each item is explained below):

1. Update the callers: argus-mask 0.8.0 and argus-scout 0.4.0 send a token on synthesis. Give mask `ECHO_API_TOKEN`
   and its clone token, and set `services.echo.token_env` in scout's config.
2. If echo is published beyond loopback, set `ARGUS_ECHO_API_TOKEN`; without it synthesis and speech to text answer
   `503`.
3. Stop each of Miso, XTTS and Qwen and run `migrate_clones.py --storage-is-trusted` once from its new image. Stored
   clones answer `422` until then. Add `--keep` if you may go back to 0.4.0.
4. If you use the Wyoming bridges from another machine, set `WYOMING_BIND`; if their engine needs a token, set
   `WYOMING_<ENGINE>_TOKEN` and `WYOMING_<ENGINE>_PLAIN_HTTP_HOSTS`.
5. If Miso transcribed clips through `ARGUS_WHISPER_URL`, set `MISO_STT_URL`. If local Grok synthesis relied on
   `ECHO_CLONE_INSECURE`, set `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE`.

### Added

- **`X-Echo-Watermark` on every `/synthesise/stream`** says whether the audio carries an AI-generated-audio watermark:
  `none` on Miso (whose `/synthesise` is marked), XTTS and Qwen; `unknown` on Grok, whose audio xAI documents as marked
  by default but the relay doesn't check. `argus-echo check --speak` reports it. **Watermarking is a per-route
  property, not per engine**: the header describes the stream that carried it, and Miso's stream route is unmarked.

### Changed

- Every engine image pins its Python base image by digest. Dependabot looks for new digests weekly.
- **Echo's access settings are named `ARGUS_ECHO_*`** (argus-cortex ADR-0010): `ARGUS_ECHO_API_TOKEN`,
  `ARGUS_ECHO_CLONE_TOKENS`, `ARGUS_ECHO_CLONE_INSECURE`, `ARGUS_ECHO_REQUIRE_CONSENT` and
  `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE`. The old names (`ECHO_*`, `GROK_SYNTHESIS_INSECURE`) still work and log a
  deprecation once; the new name wins when both are set. Error messages name the new ones. **Migration:** rename them in
  `.env` when it suits. In the suite file, keep `ECHO_API_TOKEN` while argus-mask or agent-composer reads it. An image
  built before this ignores the new names: this compose file passes both, a stack of your own must too.
  `ARGUS_ECHO_TOKEN` is not one of them and has not changed: it is the client's side, the bearer `argus-echo check
  --speak` sends (or `--token`). The check doesn't read `ARGUS_ECHO_API_TOKEN`.
- `ARGUS_ECHO_REQUIRE_CONSENT` and the two `_INSECURE` opt-outs are read from the suite file on every request, like the
  tokens. A change there took a restart.
- A Wyoming bridge run by hand falls back to `ARGUS_ECHO_API_TOKEN`, from its environment or the suite file, when it has
  no token of its own (see Fixed, below). In 0.4.0 the TTS bridge read only `TTS_TOKEN`, and the ASR bridge sent no
  token. In compose a bridge gets neither the variable nor the file.
- `.env.example` is generated from `argus_echo.settings`, every line commented out, and adds `GROK_API_BASE`,
  `MISO_STT_TOKEN` and `ARGUS_PLAIN_HTTP_KEY_HOSTS`, which compose already read.
- **Miso's CPU-only idle docs say how a negative keep-alive combines.** They gave the idle time before
  unloading as the two keep-alives added together, so an operator on a `MISO_DEVICE=cpu` host read
  `MISO_KEEP_ALIVE_GPU=-1` with `MISO_KEEP_ALIVE_CPU=300` as a real 299 s idle timeout instead of never
  unloading. The sum now applies only to values of `0` or more; anything negative means never unload.
- **`argus-echo check` says when it falls back to `tts`.** An engine whose `/health` names no capabilities is still
  checked as text to speech, but the report now has a `capabilities` line saying that is a fallback and why, and the
  `/health` line reads `capabilities=none named` instead of `capabilities=tts`.
- **Synthesis names the engine, model and clone.** `/synthesise` returns `engine`, `model`, `clone` and
  `renderer`; `/synthesise/stream` sends `X-Echo-Engine`, `X-Echo-Model`, `X-Echo-Clone` and `X-Echo-Renderer`.
  `X-Echo-Model` is the response's `model` value: Qwen's speaking slot (`base` or `custom_voice`), Miso's
  `MISO_MODEL`, XTTS's checkpoint (or `xtts-v2` for stock), or Grok's voice id. Grok's `renderer` is `xai`.
  Existing `X-Echo-Checkpoint` / `X-Echo-Weights` stay.
- **STT retention is explicit.** The whisper engine stores no transcribed audio and no transcript.
  `/transcribe` already said so; `/transcriptions` and `/transcribe/stream` now say the same. MP4/M4A decode
  still uses a private temporary file that is deleted afterwards.
- **Qwen is held to the root ruff rules** (check and format), like whisper, wyoming and grok (#8).
- **Breaking: a Miso server started by hand listens on `127.0.0.1`.** `python miso_server.py` and `run_server.sh`
  bound every interface while `UVICORN_HOST` was unset, and synthesis is unauthenticated. The image now sets
  `UVICORN_HOST=0.0.0.0` itself, so containers are unchanged. **Migration:** a hand-started server that other
  machines call sets `UVICORN_HOST=0.0.0.0` (in `run.env` for `run_server.sh`).
- **Python 3.11 is dropped; the engine images run on Python 3.13** (#198). The package needs 3.12 or newer and is
  tested on 3.12 and 3.13. The Grok, Whisper, XTTS, Qwen and Wyoming images are built on `python:3.13-slim`. XTTS
  and Qwen keep every pinned version; XTTS adds the backports of the stdlib modules 3.13 removed
  (`audioop-lts`, `standard-aifc`, `standard-chunk`, `standard-sunau`), and both now pin `setuptools`, which torch
  needs and the base image stopped bringing in 3.12. The Wyoming bridge installs `audioop-lts`, so resampling
  keeps the C `audioop`. Miso stays on 3.12: its environment is locked for `>=3.12,<3.13`. `engines.yml` tests each
  engine on the Python its image runs.
  Seeded XTTS and Qwen audio is byte-identical between the 3.12 and 3.13 images (#232, measured on an RTX 4060;
  docs/api.md#reproducibility).
- **argus-cortex 0.23, argus-ci v1.4.0, Python 3.12 floor.** cortex 0.23 needs Python 3.12+, so the package, CI and
  every engine image move off 3.11 (Miso's environment is now `>=3.12,<3.13`). The XTTS and Qwen engines hash
  checkpoints with `argus_cortex.hashing.sha256_cached` and the XTTS weight check with `sha256_file` instead of local
  copies.
- `gpu-tenant.yaml` records that Qwen 1.7b with `both` was tried on dragon's RTX 4060 and did not fit: Base
  loaded, CustomVoice OOMed, peak 7176 MiB on the process (#6). Qwen `vram_mb` stays 5800, the 0.6b `both` figure.

- Grok clamps `optimize_streaming_latency` to xAI's 0-2 range. A value outside it was a `422`.
- Qwen's `POST /admin/load` takes a body without `checkpoint` as the stock models, as `null` already was. It was a
  `422`.

### Fixed

- Miso recovers when the request that was loading the model is cancelled. The state stayed `loading`, and every later
  request got `503`.
- Whisper's `/transcribe/stream` transcribes the last part-frame (under 32 ms) sent before `end`. It was dropped.
- Grok gives back the daily-budget characters of a request xAI answered with no audio.
- Grok's `GET /clones` answers `502` when xAI has more pages than it reads. It returned a partial list as if it were
  complete.
- XTTS treats cuBLAS, cuDNN and NCCL errors as GPU faults: the documented `500`, and an unhealthy `/health`. Only
  messages containing "cuda" counted, so a broken worker stayed in service.
- XTTS's clone download fails when S3 can't return `meta.json`. It sent an archive without it.
- The Wyoming TTS bridge waits 2 s, not 10 s, for XTTS's languages before it answers Describe from its last list.
- `StreamFormat.from_headers` raises `ValueError` for an unknown `X-Audio-Format`. It raised `KeyError` later, in
  `sample_width`.
- XTTS no longer rewrites its stock `model.pth`. coqui-tts saves that legacy file back over itself the first time it
  loads, so a new container's first request failed (`500`, "checkpoint files changed while they were being loaded")
  and every later one ran on a file other than the one checked at build. A legacy fine-tuned `model.pth` now loads
  from the read-only checkpoint root too. **Migration:** the stock model's `weights_fingerprint` changes to that of
  the pinned file; update a client that pins the old one.
- The Wyoming ASR bridge answers an utterance over its audio cap with an empty transcript. It transcribed the first
  part and returned it as the whole utterance.
- `migrate_clones.py --dry-run` (XTTS, Miso, Qwen) says a pickle `would be deleted`, not `deleted`, and no longer
  unpickles anything, so it can't say whether a clone will convert.
- XTTS's `503 GPU OOM` no longer carries `detail` or `gpu`, and its clone download and import `500`s (and Miso's
  import `500`) no longer carry the exception text. All give a `request_id` that names the log line. **Migration:**
  read the cause from the engine's log.
- Qwen's `_refuse_unmigrated` no longer assumes every exception has a botocore `response` dict.
- Duplicate `Content-Length` headers on upload routes are `400` on Miso, XTTS, Qwen and Grok.
- Qwen's stream lease is handed off only after the start log, so a failing log handler still releases it.
- Miso reports a corrupt stored clone as malformed even when the parser raises something other than `ValueError`.
- Miso's fallback `audio_url` uses a specific bind address, and skips a loopback hostname result on a wildcard bind.
- Miso brackets an IPv6 `MISO_PUBLIC_HOST` in the fallback `audio_url`, as it did an IPv6 bind address.
- Grok refuses to start when `GROK_MEDIA_TTL_S` and `GROK_MEDIA_MAX_FILES` are both `0`. Nothing then deleted a stored
  WAV, so any caller who may synthesise could fill the volume. **Migration:** set at least one above `0`.
- Miso `DELETE /clones/{id}` returns a generic 500 message and a `request_id`; the detail stays in the log.
- GPU memory stats on Miso, XTTS and Qwen read allocated, reserved and total from the current device.
- Grok treats a whitespace-only `language` as English, and caller-facing xAI errors no longer include the upstream body or key status.
- Wyoming bridges publish on `WYOMING_BIND` (default loopback), not `ECHO_BIND`, and compose never gives them
  `ARGUS_ECHO_API_TOKEN` as their engine token (ADR 0014). **Migration:** if you widened `ECHO_BIND` to reach a bridge
  from another machine, set `WYOMING_BIND` too (a bridge that holds a token has no authentication of its own, so
  widening `WYOMING_BIND` lets anyone who reaches it use that token). A bridge whose engine needs a token is given one
  in `WYOMING_<ENGINE>_TOKEN`; without it the bridge sends none. Whisper accepts only the `ARGUS_ECHO_API_TOKEN` value,
  so put that in `WYOMING_WHISPER_TOKEN`. The token goes over plain http, compose's default, only to loopback or a host
  named in `WYOMING_<ENGINE>_PLAIN_HTTP_HOSTS` (for example `whisper:8031`; for a bridge run by hand, the allowlist is
  `ARGUS_PLAIN_HTTP_KEY_HOSTS`). Those are empty by default, and
  `WYOMING_GROK_PLAIN_HTTP_HOSTS` no longer defaults to `grok:8031`: set it, or the Grok bridge's token stops being
  sent. A bridge run by hand, outside compose, now sends `ARGUS_ECHO_API_TOKEN` (or its old name, `ECHO_API_TOKEN`)
  when its environment or a suite file it can read has it and `TTS_TOKEN` / `STT_TOKEN` is unset or empty (a
  whitespace-only value sends no token and does not fall back), so whoever
  reaches that bridge's port spends the caller token.
- The default Miso tokenizer and Qwen stock weights are pinned to Hub commits.
- `/analyze-clips` on XTTS and Miso reports `speech_seconds: null` when voice activity detection fails. It reported
  the clip's full length, as if all of it were speech. **Migration:** a client should treat `null` as unmeasured.
- XTTS's loudness report gives `gain_db` when it falls back to peak normalisation, and drops the loudness figures of a
  LUFS pass that failed partway.
- XTTS and Miso keep a whole-number float `num_clips` (`5.0`) from an imported clone's sidecar. They stored `0`.
- Miso's local storage lists every key that starts with the prefix: without a trailing `/`, a prefix that also named
  a directory left out its siblings (`voices/a.json` beside `voices/a/`).
- XTTS and Qwen take a clone's bare `companion_id` as `voice_clone_id`, as Miso does. They answered `422` to anything
  but the full key, so a client that sends the bare id (argus-mask does) couldn't speak in a clone on them. The owner
  check is the same for both forms.
- Miso's `/clones/import` refuses a clone whose `ref_audio` holds NaN or infinite samples (`422`). It was stored and
  every synthesis in that voice got the corrupt reference.
- `gpu-tenant.yaml` declares 18700 MiB for Miso (was 18500). Its measured peak, 18.1 GB, doesn't say GB or GiB; read
  as GiB it is 18534 MiB, over the old budget. **Migration:** a deployment with its own copy of the manifest should
  raise Miso's `vram_mb` too.
- **The Miso image starts again.** Its Dockerfile did not copy `stt_opt_in.py`, which the server imports, so an image
  built since that file was added stopped with `ModuleNotFoundError`. A repo test now checks that every image copies
  the engine modules its server imports.
- XTTS drops the model when a move to the CPU fails part-way. The state stayed `gpu` with the weights on two devices,
  and every later request ran on them; now `/health` says `error` and the next request loads the model again.
  A move that dies on a CUDA error other than out-of-memory makes `/health` `503 gpu_error`, as one in synthesis does.
- Miso's `/clones/import` answers `404` only when another consumer owns the id. A file missing from its storage was
  also reported as `404`; it is a `500`.

### Security

The access settings below go by their `ARGUS_ECHO_*` names. The old names are deprecated aliases (see Changed, above).

- **Breaking: stored clones are `prompt.safetensors`, and Miso, XTTS and Qwen no longer unpickle a clone** (ADR 0012).
  0.3.0 stopped unpickling uploaded archives but still loaded each stored `prompt.pt` with
  `torch.load(weights_only=True)`, which has known bypasses, so write access to clone storage could run code in the
  engine. **Migration, once per engine:** clones stored by any earlier version answer `422` until you stop the engine
  and run `migrate_clones.py --storage-is-trusted` from its image
  ([docs/voice-cloning.md](docs/voice-cloning.md#migrate-stored-clones)). They keep their `voice_clone_id`, name,
  owner and sound. An older version can't read a converted clone: use `--keep` if you may go back. The command
  unpickles the old files, so it refuses to run without that flag: if anyone else could have written to that storage,
  empty the `voice_clones/` storage and make the clones again instead. If an XTTS or Qwen engine
  before 0.3.0 imported an archive you don't trust, code may already have run on it: rebuild it, replace its
  credentials, and empty `voice_clones/` and remake the clones on it and every other engine sharing those S3 keys
  instead of migrating them.
- **Optional caller bearer `ARGUS_ECHO_API_TOKEN` for routes that had no token.** Synthesis on Miso, XTTS and Qwen,
  `/analyze-clips`, and Whisper's STT writes stay open on a loopback bind while the token is unset, and answer
  `503` when the published bind is not loopback until a token is set. Once set, the token is required on
  loopback too. On Miso, XTTS and Qwen, a named consumer's `ARGUS_ECHO_CLONE_TOKENS` bearer is also accepted on those
  routes so callers speaking in owned clones can authenticate with a single `Authorization` header. Reads,
  `/admin/*` and the clone routes (and Grok's synthesis) keep their existing rules. Compose passes `ECHO_BIND` as
  `ARGUS_PUBLISHED_BIND`. In compose, a Wyoming bridge sends only the token set for it in
  `WYOMING_<ENGINE>_TOKEN` and never falls back to `ARGUS_ECHO_API_TOKEN` (see Fixed, above).
- **Breaking: XTTS and Qwen speak in an owned clone's voice only for its owner**, as Miso does. `/synthesise` and
  `/synthesise/stream` with an owned clone's `voice_clone_id` need the owner's `ARGUS_ECHO_CLONE_TOKENS` bearer; any other
  caller gets the `422` a missing clone gets. A clone with no recorded owner stays open. `voice_clone_id` must be the
  clone's own key, `voice_clones/<id>/prompt.pt`, or its bare id. **Migration:** a client that speaks in its own clones sends its
  token on synthesis too. Give a Wyoming bridge the owner's token with `WYOMING_XTTS_TOKEN`, `WYOMING_MISO_TOKEN` or
  `WYOMING_QWEN_TOKEN` and, on a compose network, name the engine in `WYOMING_XTTS_PLAIN_HTTP_HOSTS` (`xtts:8031`),
  `WYOMING_MISO_PLAIN_HTTP_HOSTS` or `WYOMING_QWEN_PLAIN_HTTP_HOSTS`.
  **Update these first:** argus-mask before 0.8.0 and argus-scout before 0.4.0 don't send every token this needs, and
  agent-composer's rag-chat sent none to XTTS when this was written, so their owned clones stop speaking until they do. Synthesis with a clone now reads its `meta.json`
  from S3 each time, cached or not, so it fails while S3 is down.
- **A clone's owner can't be lost to a damaged, half-stored or half-deleted clone.** Miso, XTTS and Qwen treated a
  corrupt `meta.json` as "no owner"; they now answer `500`. Miso and XTTS stored the prompt before its `meta.json`, so
  a failed second write left a new clone with no owner; the prompt is now written last. XTTS and Qwen delete `meta.json` last, and keep it when S3 refuses
  another object, as Miso does.
- **`GET /clones` no longer names a clone's owner** on Miso, XTTS and Qwen. The route takes no token, and it returned the
  consumer's name from `meta.json`.
- Miso's clone download `500` no longer carries the exception text; it gives a `request_id` that names the log line.
- **A Wyoming bridge with no token no longer offers owned clones**, which the engine would refuse to speak in.
- **`/clone-voice` records an optional consent record id.** The form field `consent_id` is presence- and
  format-checked and written to the clone's `meta.json` on Miso, XTTS and Qwen. Grok keeps no `meta.json`:
  the id is stored in `GROK_DATA_DIR/consent.json` against xAI's voice id, and the consent wording must
  cover sending the voice to xAI. Echo does not verify that `consent_id` exists in an external consent
  store; it only checks presence/format and records the caller-supplied id. Default off, so existing
  clients keep working. `ARGUS_ECHO_REQUIRE_CONSENT=1` refuses a clone request that omits `consent_id`.
- **Watermarking is documented per engine and per route (#7).** Miso keeps SilentCipher on `/synthesise` and leaves
  `/synthesise/stream` unmarked, so watermarking is a property of the route that produced the audio, not of the
  engine: Miso's stream route ships unmarked audio while `/synthesise` is marked, and `X-Echo-Watermark` says
  `none` on that stream; its watermark key is unchanged. The unmarked stream is an accepted exception: smk762 decided
  it on 2026-12-23 ([#7](https://github.com/smk762/argus-echo/issues/7)). The mark needs the whole clip, which would cost
  the stream its low first-byte latency ([docs/miso-api.md](docs/miso-api.md)). XTTS and Qwen stay unmarked. Grok is documented
  as vendor-marked by default per xAI's docs; the relay does not read or forward `x-watermark`, and this team's
  Console setting was not measured. Echo adds no detection route.
- **Miso's `/clones/import` refuses an archive whose `engine` names another engine.** An XTTS or Qwen prompt already failed Miso's field checks (no `ref_audio`), but a Miso-shaped `prompt.safetensors` or `meta.json` labelled `xtts` or `qwen-tts` used to import. The prompt metadata and sidecar are now read the same way XTTS and Qwen read theirs, and a foreign name is `422`.
- **Miso does not upload `/clone-voice` reference clips to the suite Whisper URL unless opted in.** An empty
  `MISO_STT_URL` again means no transcription. It no longer falls through to `ARGUS_WHISPER_URL` (environment or
  suite file), and compose no longer copies that name into `MISO_STT_URL`. Set `MISO_STT_URL`, or the old name
  `MISO_WHISPER_URL`, to an absolute `http(s)` URL before clip audio is sent; `off` keeps transcription off.
  `/health` reports `stt_enabled`, `stt_source` and `stt_suite_whisper_ignored` (true when a suite Whisper URL is
  set and not used). A `/clone-voice` that would have used that fallback logs `clone_stt_suite_fallback_ignored`;
  one that sends clips logs `clone_reference_to_stt` with the variable that opted in. **Migration:** a deployment
  that relied on the 0.4.0 fallthrough must set `MISO_STT_URL` explicitly (for example `http://whisper:8031`).
- **Miso's synthesis owner check has no way past it, and `GET /clones` gives no transcript.** Inside the server,
  a caller that left out the consumer skipped the owner check on an owned clone (the routes always passed it, so
  no request did). Left out, it is now the caller with no bearer, who gets no owned clone. `GET /clones`, which
  takes no token, leaves a `ref_text` or `reference_text` field out of each `meta.json` it lists: this server
  never wrote one there, but a `meta.json` from an older writer could carry the clone's reference transcript.
- **Grok's synthesis has its own development opt-out, `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE`** (ADR 0011). `ARGUS_ECHO_CLONE_INSECURE=1`, named
  for cloning, also opened Grok's billed `POST /synthesise` and `POST /synthesise/stream` while no
  `ARGUS_ECHO_CLONE_TOKENS` was set. It now opens only the clone routes; synthesis stays `503` unless
  `ARGUS_ECHO_GROK_SYNTHESIS_INSECURE=1` (same values and loopback rule). A local Grok setup that relied on the clone flag for
  synthesis must set the new one. `/health` `synthesis_token_required` follows the new variable.
- **Grok's daily character budget survives a restart** (ADR 0009). The per-UTC-day count of characters sent to xAI lived only
  in process memory, so a crash, redeploy or restart (a deploy, or anything that can restart the container) reset
  `daily_chars.used` to 0 and let synthesis pass `GROK_DAILY_CHARS` — another full allowance the same UTC day. The
  count is now stored under `GROK_DATA_DIR` (`daily-chars/<YYYY-MM-DD>.json`), keyed by the UTC date, read back
  before synthesis and reloaded on the next request. A request is `503` if that count cannot be recorded, so xAI
  is not called without it. The limit stays one total for the engine, shared by every consumer and by every
  process that shares that directory, not a per-consumer allowance. A record that cannot be read is treated as
  already spent, so a corrupt file cannot reset the cap. The check and the charge run under a lock file in that
  directory; a request that cannot take the lock is `503` too, never run without it. **Migration:** none. Deleting that file, or pointing
  `GROK_DATA_DIR` at an empty directory, starts the day again.
- **`ARGUS_ECHO_CLONE_INSECURE=1` counts only on a loopback bind** (ADR 0010). On every TTS engine it opened the clone routes (and
  Grok's synthesis) on any bind, a container on `0.0.0.0` included. Like `ARGUS_ADMIN_INSECURE`, it now needs the
  server listening on loopback (`UVICORN_HOST`) and `ARGUS_PUBLISHED_BIND` set and loopback; otherwise the routes
  stay closed (`503`) until `ARGUS_ECHO_CLONE_TOKENS` names a consumer. Compose no longer passes
  `ARGUS_ECHO_CLONE_INSECURE` through: it can't apply in a container.
- **A Grok voice is its owner's.** Grok's `DELETE /clones/{voice_id}` took any consumer's token, so one consumer
  could delete a voice another made. Grok now records the consumer that made each voice through `/clone-voice` in
  `GROK_DATA_DIR/owners.json` and answers `404` to every other caller on `DELETE`, under a lock, as Miso, XTTS and
  Qwen do (#141). A voice with no recorded owner (made in the xAI console, or before this release, or after
  `owners.json` was lost) is nobody's: every consumer's token gets `404` and xAI is not called, so a missing
  record never opens the team's voices to every consumer. If the owner can't be recorded, `/clone-voice` answers
  `500` and deletes the voice it made at xAI (best effort). **Migration:** delete a voice with no record in the
  xAI console, or add `"<voice_id>": "<consumer>"` to `GROK_DATA_DIR/owners.json` to give it to a consumer.

## [0.4.0] - 2026-12-14

### Security

- **An owned clone is its owner's** (#141, option 1). On Miso, XTTS and Qwen, a clone whose `meta.json` records an
  `owner` answers `404` to every other caller on `GET /clones/{id}/download`, `DELETE /clones/{id}`, `/clone-voice`
  under its id and `/clones/import` onto it (`replace=true` included): another consumer could overwrite a clone and
  take it over. The check runs under the clone's write lock (Miso gains one). A clone with no recorded owner (made
  before owners were recorded, or under `ECHO_CLONE_INSECURE=1`) stays open to every caller; an anonymous
  `ECHO_CLONE_INSECURE` caller is nobody's owner. `GET /clones` and synthesis on Miso, XTTS and Qwen
  are unchanged for ownership; Grok's synthesis token rule is the later entry in this section.
  **Migration:** a consumer that downloaded, replaced or deleted another consumer's clones now gets `404`; the
  owner has to do it.
- The Qwen image no longer installs orjson (code execution and altered JSON, CVE-2026-111182 and others, no fix
  upstream) or gradio, which brought it in. Only qwen-tts's demo CLI imports gradio; the engine never did.
- **Grok stops at a daily character budget.** The engine counts the characters it sends to xAI each UTC day and
  answers `429` (with `Retry-After` until midnight UTC) once `GROK_DAILY_CHARS` would be passed, without calling
  xAI. The default is 250,000 characters, about $3.75 a day (#139); `0` removes the limit. Until now only the
  network bounded what a caller could bill. `/health` gains `daily_chars` (`limit`, `used`).
  **Migration:** a deployment that speaks more than 250,000 characters a day raises `GROK_DAILY_CHARS`.
- **Breaking: Grok's synthesis needs a named consumer's token** (#140). `POST /synthesise` and
  `POST /synthesise/stream` on the Grok engine were open to anyone who could reach the port, and every utterance
  is billed to the operator's xAI team. They now take the clone routes' guard: `Authorization: Bearer <token>`
  with a token from `ECHO_CLONE_TOKENS`, `401` without one, closed (`503`) while none is configured unless
  `ECHO_CLONE_INSECURE=1`. The consumer's name is logged on each call. `/health` gains
  `synthesis_token_required`. Synthesis on Miso, XTTS and Qwen is unchanged. **Migration:** give each Grok client
  (argus-mask, agent-composer) a `consumer:token` pair in `ECHO_CLONE_TOKENS` and have it send the token; a
  client that only switched its TTS URL to Grok now gets `401` or `503`. The Wyoming bridge takes the token as
  `TTS_TOKEN` (`WYOMING_GROK_TOKEN` in compose) and keeps it off plain http to a host that is not loopback or in
  its `ARGUS_PLAIN_HTTP_KEY_HOSTS` (in compose `WYOMING_GROK_PLAIN_HTTP_HOSTS`, default `grok:8031`).
  `argus-echo check --speak` takes `--token` or `ARGUS_ECHO_TOKEN`, under the same plain-http rule.
- **Breaking: `/admin/*` uses argus-cortex's `admin_bearer`; `ARGUS_ADMIN_INSECURE` no longer works in a
  container.** Miso, XTTS, Qwen and Whisper drop their hand-written opt-out. With `ARGUS_ADMIN_TOKEN` unset the
  routes stay `503` unless `ARGUS_ADMIN_INSECURE` is exactly `1` (`true` and `yes` no longer count), the server
  listens on loopback (`UVICORN_HOST`) and `ARGUS_PUBLISHED_BIND` is set and loopback; the `503` says which is
  missing. Every image listens on `0.0.0.0` (XTTS, Qwen and Whisper through `UVICORN_HOST`, which replaces
  `--host`; Miso by default), and compose no longer passes `ARGUS_ADMIN_INSECURE` through.
  **Migration:** set `ARGUS_ADMIN_TOKEN` for every compose deployment; a server run by hand for development sets
  `UVICORN_HOST=127.0.0.1 ARGUS_PUBLISHED_BIND=127.0.0.1 ARGUS_ADMIN_INSECURE=1`.
- `filelock` 4.3.3 in the Miso lock and the XTTS and Qwen image constraints (was 4.2.12 and 4.2.4), which clears
  30 advisories fixed in 4.3.0.
- docs/grok.md and docs/api.md state that compose publishes every port on `ECHO_BIND`, `127.0.0.1` by default; a repo
  rule keeps it so.
- Miso's image copies uv 0.11.9 from `ghcr.io/astral-sh/uv`, pinned by digest, instead of piping astral's live install
  script into `sh` at build time.
- ADR 0005 records the torch pins below 2.10 (GHSA-63cw-57p8-fm3p) as an accepted risk, with the surface left exposed
  and when to revisit.
- **Breaking: the clone routes need a named consumer's token.** `POST /clone-voice`, `POST /clones/import`,
  `GET /clones/{id}/download` and `DELETE /clones/{id}` on Miso, XTTS and Qwen (`/clone-voice` and
  `DELETE /clones/{voice_id}` on Grok) were open to anyone who could reach the port. They now need
  `Authorization: Bearer <token>` with a token from `ECHO_CLONE_TOKENS` (`consumer:token` pairs), answer `401`
  without one, and are closed (`503`) while none is configured unless `ECHO_CLONE_INSECURE=1`. The engine logs the
  consumer's name on each call (never the token) and records it as the clone's `owner` in `meta.json` on create
  and import. An owned clone answers `404` to every other caller on `GET /clones/{id}/download`,
  `DELETE /clones/{id}`, `/clone-voice` under its id and `/clones/import` onto it. `GET /clones`, `/speakers`,
  `/analyze-clips` and synthesis are unchanged.
  **Migration:**
  1. Generate one token per consumer (`openssl rand -hex 32`) and set
     `ECHO_CLONE_TOKENS=argus-mask:<token-a>,agent-composer:<token-b>` in `.env` or the suite file.
  2. argus-mask (Voices page) and agent-composer (`rag-chat` `/api/voice/clones*` and its `/clone-voice` proxy)
     call these routes with no bearer today: give each its token and have it send `Authorization: Bearer <token>`
     on `/clone-voice`, `/clones/import`, `/clones/{id}/download` and `DELETE /clones/{id}`. Until they do, their
     clone management fails with `503` (no tokens set) or `401`.
  3. For local development only, `ECHO_CLONE_INSECURE=1` keeps the routes open while no token is set.
- **A GPU engine never hands a token to a plain-http broker**, by argus-cortex 0.21's broker client (0.19 sent
  `ARGUS_GPU_BROKER_TOKEN` and the admin token to `ARGUS_GPU_BROKER_URL` however it was written). With a plain
  `http://` URL to a host that is not loopback or listed in `ARGUS_PLAIN_HTTP_KEY_HOSTS`: a broker token is never
  sent, the broker counts as unreachable and Miso, XTTS, Qwen and Whisper take leases from
  `ARGUS_GPU_BROKER_FALLBACK`; with no broker token they register without the admin token, so the broker can't
  unload their models. **Migration:** point `ARGUS_GPU_BROKER_URL` at iris's https address, or list a trusted LAN
  host in `ARGUS_PLAIN_HTTP_KEY_HOSTS`.
- **Miso's `GET /media` serves generated audio only.** A clone's files (`voice_clones/...`: `prompt.pt`,
  `meta.json`) were readable through it on the local backend by anyone who could reach the port.
- **XTTS, Qwen and Grok cap a request body before parsing it.** FastAPI reads a body (spooling multipart to disk)
  before the token check runs, so a caller with no token could make the engine take in a body of any size before
  the `401`. As on Miso, a POST to `/clone-voice`, `/analyze-clips` or `/clones/import` (XTTS, Qwen), and to
  `/clone-voice`, `/synthesise` or `/synthesise/stream` (Grok), over its cap is `413` from its `Content-Length`,
  or as soon as a chunked body passes the cap; a malformed `Content-Length` is `400`.
- `/clone-voice` on Miso and XTTS checks the clone's owner once the clips are read, before preprocessing, STT or
  the GPU, so another consumer's id answers `404` without costing that work. The check before writing stays.

### Changed

- **argus-cortex 0.22** (`>=0.22,<0.23`, was 0.19) in the package, every engine and the Wyoming bridge, which now
  installs it for the plain-http token rule. The engines' own copy of the plain-http broker rule is gone: cortex's
  broker client holds it. **Migration:** cortex 0.20 reads a root-owned suite file only as `root:argus` mode `640`
  (argus-cortex's changelog has the host steps). Cortex 0.22 no longer reads `ARGUS_ADMIN_OPEN`, the old name of
  `ARGUS_ADMIN_INSECURE`: a development setup that still sets only the old name gets `503` on `/admin/*`.
- CI calls argus-ci at its `v1.0.0` release, pinned by commit SHA, instead of the moving `@v1` tag; Dependabot proposes each later argus-ci release as a PR.
- Package metadata: Trove `Topic ::` classifiers, so PyPI lists the package under its subject. They reach PyPI with the next release.
- **Every engine image runs as `echo` (uid/gid 1000), never root.** The XTTS and Qwen images bake their weights as
  that user, and Miso's image sets `MISO_DATA_DIR=/data` (compose already did). **Migration:** host directories
  compose bind-mounts writable must be writable by uid 1000: `sudo chown -R 1000:1000 data/miso data/grok` and
  Miso's Hugging Face cache (`cache/huggingface`, or the directory `HF_HOME` points at). The suite file is still
  read through `group_add: ["8120"]`.
- **The suite settings directory is mounted in every engine** (#72). `compose.yaml` mounts the host's `/etc/argus`
  read-only and adds `group_add: ["8120"]`, so the engines read `/etc/argus/suite.env` (root-owned, group argus,
  mode 640; cortex ADR-0009) with no override file. A host without the directory still starts.
  `compose.suite.yaml` now only swaps the directory for `ARGUS_SUITE_DIR`. **Migration:** `ARGUS_SUITE_ENV` (a
  file path) is gone. Move a root-owned suite file to `/etc/argus/suite.env`, or point `ARGUS_SUITE_DIR` at the
  directory that holds it.
- **argus-cortex `>=0.19,<0.20`** for the package and every engine (#78); the XTTS and Qwen images and Grok's
  requirements pin `argus-cortex==0.19.0`. The engines drop their copies for cortex's shared versions:
  `TTSState` (Miso, XTTS, Qwen) and `State` (Whisper) become `argus_cortex.ModelState`, `_clamp01` (Miso, XTTS,
  Qwen) becomes `argus_cortex.clamp01`, and `_env_int` (Whisper, Grok) becomes `argus_cortex.settings.get_int`.
  The wire is unchanged (`model_state` is still `state.value`), but two behaviours move:
  - In clip analysis, a reference clip whose SNR or XTTS consistency can't be measured (NaN) now scores 0 on that
    measure and ranks lowest; the copy gave it 1, so it ranked as the cleanest clip.
  - An integer setting that isn't an integer (`STT_CONCURRENCY=two`, `GROK_MAX_CHARS=abc`) logs a warning naming
    the variable and uses the default, instead of failing at import. The `max(1, ...)` bounds still apply.

  cortex 0.19 also changes how the suite file reads quoted values (`KEY="abc" # note` is now `abc`, and a value
  holding its own quote character is a bad line, read as unset): check a suite file with quoted values when you
  upgrade.
- **Grok reuses its connections to xAI.** One pooled client serves every request, and idle connections are kept
  for `GROK_KEEPALIVE_S` (default 300), so a request no longer pays for a DNS lookup and a TLS handshake. Measured
  on a host whose first DNS resolver times out: first audio in 0.44–0.56 s instead of 4.5 s. The key is still read
  for each request, so rotating `XAI_API_KEY` needs no restart.
- The four Wyoming bridges in `compose.yaml` are marked `# nosemgrep: service-peer-label` (they serve Wyoming, not HTTP), so argus-ci's `service-peer-label` rule passes.
- argus-cortex `>=0.16.1,<0.17` for the package and every engine (with the `[remote,yaml]` extras in the engines);
  the XTTS and Qwen images pin `argus-cortex==0.16.1`, and Miso moves from a git commit to the release.
- **`/health` `status` is `degraded` while `model_state` is `error`** (the last load failed), where it was `ok`.
  It is still a `200`, and `error` still holds the reason on Miso and Whisper.
- **Miso finds the speech-to-text engine as an argus-cortex peer.** `MISO_STT_URL`, then `MISO_WHISPER_URL`, then
  the suite-wide `ARGUS_WHISPER_URL` (environment or suite file). An empty `MISO_STT_URL` used to mean "no
  transcription"; it now falls through to `ARGUS_WHISPER_URL`, so a host that sets that name gets `/clone-voice`
  transcripts from it (and a `502`/`503`/`504` when it fails) without setting anything for Miso. `MISO_STT_URL=off`
  keeps transcription off. **Migration (superseded by [0.5.0]):** this changed where voice audio went in 0.4.0. On a host that set
  `ARGUS_WHISPER_URL` (environment or suite file) and left `MISO_STT_URL` empty, 0.4.0 started sending the
  reference clips of every `/clone-voice` with an empty `reference_text` to that engine unless `MISO_STT_URL=off` was
  set. **Withdrawn in [0.5.0] Security:** an empty `MISO_STT_URL` no longer falls through to `ARGUS_WHISPER_URL`, so
  `MISO_STT_URL=off` is no longer needed to keep clips on the Miso host. A value that is not an absolute `http(s)` URL now stops Miso at startup, naming the
  variable, instead of failing on the first clone.
- compose: a Wyoming bridge whose `WYOMING_*_ENGINE_URL` is unset uses the engine's suite-wide URL when the shell
  or `.env` sets it (`ARGUS_XTTS_URL`, `ARGUS_MISO_URL`, `ARGUS_TTS_URL` for Qwen, `ARGUS_WHISPER_URL`), then the
  engine in the compose project as before. `MISO_STT_URL` no longer falls back to `ARGUS_WHISPER_URL` (see [0.5.0] Security).
- `GET /health` is no longer listed in an engine's `/openapi.json` (`install_health` registers it outside the
  document).
- `gpu-tenant.yaml` gives Qwen `vram_mb: 5800`, measured for compose's default (0.6b with `both`, which can clone)
  on dragon's RTX 4060 with 0.3.0: 4366 MiB loaded, 5178 MiB peak speaking a short clone, 5692 MiB speaking 27 s
  clones (a longer generation grows the working set, and torch keeps it cached), 178 MiB evicted (#6). The
  4800 it replaces was measured for 1.7b CustomVoice only, and its guess that 0.6b `both` would fit inside it was
  wrong.
- Miso `/clone-voice` no longer stores a `reference_text` that doesn't match the stored audio (a clip failed
  preprocessing, or `MISO_REF_MAX_SECONDS` cut the reference): it is replaced by `MISO_STT_URL`'s transcript
  (`reference_text_discarded` says why), or refused with `422` without one. `num_clips` leaves out clips the cap
  cut out entirely.
- Qwen answers only a real CUDA out-of-memory with the retryable `503 GPU OOM`; any other CUDA error is a `500`.
  A `422` from a library `ValueError` says `Invalid TTS request` (the detail is logged) and, like every error
  body, carries `request_id`.
- XTTS `/clones/import` refuses latents not shaped as XTTS-v2's (`speaker_embedding` (1, 512, 1),
  `gpt_cond_latent` (1, T ≤ 1024, 1024)).

### Added

- **Grok Voice, a hosted TTS engine** (`engines/grok/`, #67). It serves the `tts` contract by relaying to xAI's
  `POST /v1/tts` with the operator's `XAI_API_KEY`: `/synthesise/stream` sends xAI's 24 kHz PCM as `pcm_f32le` as it
  arrives, `/synthesise` stores a WAV served at `/media/{name}`, `/speakers` lists xAI's built-in voices without
  loading anything, and `/clones`, `/clone-voice` and `DELETE /clones/{id}` map onto xAI's custom voices (creating
  one through the API needs an xAI Enterprise plan, otherwise `403` pointing at the console). No model, no GPU, no
  iris resident and no `/admin/*`. `/health` is `model_state: "cpu"` with a key and `degraded` without one. Compose
  profile `grok` on `8145` (peer `grok`), a `wyoming-grok` bridge on `10244`, image
  `ghcr.io/smk762/argus-echo-grok`. Every utterance is billed to the key's xAI team. See docs/grok.md.
- **The published docs stay importable by the handbook** (smk762/argus-handbook#28). `tests/test_docs_publishable.py`
  holds `README.md` and `docs/*.md` to docs.dragonhound.dev's import rules: a `#` title first, no raw HTML, the
  handbook's opsec gate, relative links that resolve, and every guide linked from the README. `docs/miso-api.md`
  now gives its `/media/{key}` examples as storage keys, since the gate read the full URL path as a host mount.
- **`GET /health` is also argus-cortex's `ServiceHealth`** on every engine (`argus_cortex.service.install_health`,
  smk762/argus-cortex#212): `service` (`argus-echo`), `version` (the echo release, as `image.version`), `build`
  (the commit), `status`, `started_at`, `checks`, `peer`, `wire`, `read_only` and `service_version`, beside every
  field it had, which keep their names and meaning; `GET /health?checks=0` skips the check. The `503` answers are
  unchanged, body and status: `{"status": "loading"}`, Miso's `stuck` and XTTS's `gpu_error`.
- **Discovery labels** on each engine container in `compose.yaml` (`argus.peer`, `argus.service: argus-echo`,
  `argus.health: /health`, `argus.port: "8031"`), which argus-iris's agents read. The peer names are `miso`, `xtts`,
  `tts` (Qwen) and `whisper`; compose repeats each as `ARGUS_PEER`, and `/health` reports it as `peer`. The Wyoming
  bridges serve no `/health` and are not labelled.
- **The suite settings file.** Each engine copies argus-cortex's suite file (`~/.config/argus/suite.env`, or
  `/etc/argus/suite.env` in a container) into its environment at startup, for whatever is unset or empty there
  (`HF_TOKEN`, the `S3_*` credentials, `ARGUS_ADMIN_TOKEN`, the broker URL and token). `compose.suite.yaml` mounts
  it, opt-in (`COMPOSE_FILE=compose.yaml:compose.suite.yaml`). The engines run as `echo` (uid 1000), not root, and
  read it through `group_add: ["8120"]`: keep it root-owned, group argus (8120), mode 640 (see Changed).
- `argus-echo check` reports a `service` finding (the service, version, status, peer and any failed check) when
  `/health` is a `ServiceHealth`, and fails one that carries `service_version` but is not valid. An engine from
  before this change has no such finding and still passes.
- **Every engine registers with argus-iris on its own.** With `ARGUS_GPU_BROKER_URL` set (and `ARGUS_GPU_BROKER_TOKEN`
  when the broker has one), Miso, XTTS, Qwen and Whisper register `gpu-tenant.yaml` (tenant `argus-echo`) at
  startup through argus-cortex 0.15's `aregistered`, renew it every 5 minutes and sign off on shutdown; the
  registration carries `ARGUS_ADMIN_TOKEN`, which iris uses for `/admin/*`. iris places each resident on the node
  whose agent reports its container. Unset, nothing registers; a broker that is down never stops an engine
  starting. compose mounts the manifest at `/app/gpu-tenant.yaml` (`ECHO_GPU_TENANT` points at a deployment's own
  copy) and passes the two variables. No iris `services:` entry is needed any more.

### Fixed

- The Grok Wyoming bridge refreshes its clone list when asked for a `clone:` voice it hasn't seen (after a
  restart, with Home Assistant's voice list cached), instead of guessing XTTS's storage key, which Grok refused,
  leaving the clip silent.
- Grok's `DELETE /clones/{id}` treats any `2xx` from xAI as done; a `204` was answered `502`.
- Grok is linted under the full ruff rules like the other new engines.
- XTTS releases a stream's model lease when the event loop has closed under it (the lease leaked), and
  `/clone-voice` removes its temporary file when a preprocessed clip fails to write (each
  failing upload left a WAV behind).
- `/clones/import` on Miso, XTTS and Qwen answers `422`, not `500`, for an archive zipfile can't read: a zip version
  newer than the build's on all three; a corrupt compressed stream on all three; and on XTTS and Qwen also a member
  with a bad CRC, the encrypted flag or an unknown compression method, which Miso already refused. Property tests
  found these (#172).
- XTTS `/clones/import` refuses a `prompt.safetensors` whose float64 latents are finite but past float32's range
  (`422`). It stored them as infinity.
- Qwen `/clones/import` answers `422` for a `prompt.safetensors` header nested past the JSON parser's limit, ignores a
  `meta.json` nested that deep, drops a `num_clips` or `total_seconds` too large for a float, and drops characters
  that can't be encoded from the sidecar's `name`. Miso drops the same characters from the sidecar's `name` and
  `companion_id`, and ignores a `temperature` or `topk` too large for a float. Each was a `500`.
- `/clones/import` on Miso, XTTS and Qwen refuses (`422`) an archive member compressed with anything but store or
  deflate, and Miso reads a member no further than its size cap, so the size caps hold for what is actually read
  (zipfile can't bound reading a bzip2 or LZMA member). **Migration:** re-zip such an archive with deflate; every engine's own download already is.
- **Qwen and Grok abort a `/synthesise/stream` that fails after its `200`**, as Miso and XTTS do: the connection
  closes without the chunked body's terminator, so a client sees a transport error instead of a clean end of
  truncated audio. On every engine a stream that ends cleanly is now the whole utterance. **Migration:** a client
  that played whatever a Qwen or Grok stream delivered now gets an incomplete-read error on a failed render; treat
  it as a failed request.
- Miso's S3 backend defaults `S3_PUBLIC_URL` to `<S3_ENDPOINT_URL>/<S3_BUCKET_NAME>` when it is unset or empty,
  instead of `http://localhost:9000/voice` (or, through compose, an empty base): the `audio_url`s it returned pointed
  at nothing the engine stored. A set `S3_PUBLIC_URL` that is not an http(s) URL is refused at startup.
  **Migration:** a deployment that relied on the `localhost:9000/voice` default with another endpoint or bucket sets
  `S3_PUBLIC_URL` explicitly.
- XTTS and Qwen default `S3_PUBLIC_URL` the same way (`<S3_ENDPOINT_URL>/<S3_BUCKET_NAME>` when unset or empty,
  refused at startup when set to something that is not an http(s) URL). Under compose with no
  `XTTS_S3_PUBLIC_URL` / `QWEN_S3_PUBLIC_URL` their `audio_url`s were `/<key>`, with no host. **Migration:** as for
  Miso.
- Grok keeps its xAI client per event loop by the loop itself, not its `id()` (a new loop could be given a closed
  loop's client), and releases a stream's slot and xAI response when the request is cancelled mid-close.
- Whisper `/transcribe` takes its decode slot before it reads the upload into memory, so at most
  `STT_MAX_DECODES` uploads are held at once; with every slot taken it answers `503` before reading.
- XTTS `/health` still answers `503` `gpu_error` with the fault when reading its other fields fails on the broken
  device (it was a `500` with no body).
- The Wyoming ASR bridge answers a `Transcribe` whose `language` is not a string with a transcript (language
  detected) instead of dropping the round, and clears the round's audio before anything can fail.
- A pushed pre-release tag (`v0.2.0-rc1`, `v0.2.0rc1`, `v0.2.0b1`) no longer moves the images' `latest`: only a final
  `vX.Y.Z` does, on a push as on a cortex dispatch.
- **Admin auth no longer keeps a fail-open bearer, and Compose no longer invents a blank admin env.** The four GPU engines drop the module-level `bearer(..., open_when_unset=True)`. `/admin/*` stays closed (503) while the token is unset (the one opt-out is under Security above); a set token still wins and is read on each request. `compose.yaml` passes `ARGUS_ADMIN_TOKEN` through only when the host sets it, so an unset variable stays unset and the suite file can still fill it.
- **XTTS speaks text longer than one sentence limit.** The engine synthesises with `enable_text_splitting=True`,
  and coqui-tts splits text over the language's character limit (250 for English) into sentences with spaCy, which
  it doesn't declare and the image didn't install: every such utterance failed with
  `enable_text_splitting=True requires Spacy`, a streamed one as an empty body. The XTTS image now installs
  `spacy` (pinned in `constraints.txt` with its dependencies; the sentencizer needs no downloaded model), and
  `tests/test_repo_rules.py` fails if an engine splits text without it.
- Miso: `LocalStorage` normalises its own root (the server's `MISO_DATA_DIR` already was), so one given with a
  trailing slash or `./` no longer refuses every key; `/analyze-clips` stops spooling parts past `MISO_MAX_CLIPS`; a corrupt, encrypted or unknown-compression archive
  member is a `422` on `/clones/import`, not a `500`, and an imported clone's `total_seconds` comes from its
  prompt, `num_clips` only from a whole number in its `meta.json`.
- Whisper frees a backend whose load or move failed before loading another, and its eviction loop no longer starts
  a second, untracked one after moving the model to RAM.
- Qwen: a model listing no speakers gives the missing-speaker `422`, not a `500`.
- XTTS `/clone-voice` applies the 3-second speech minimum only when every clip going to the model was measured: a
  short measured clip beside one whose length could not be read is left to the model instead of refused with `422`.
- XTTS: re-cloning or re-importing a voice makes it the newest in the clone cache; the self-seeded denoise reports
  the strength it used.

### Documentation

- XTTS-v2 is the suite's cloning engine (#51): README, docs/voice-cloning.md, docs/api.md and docs/xtts.md say to
  clone on XTTS, that fine-tunes go through argus-forge's XTTS-v2 path, and that its weights are non-commercial
  (CPML), with Qwen3-TTS (Apache-2.0) as the fallback. The "design on Qwen, clone on Miso" suggestion is gone.

## [0.3.0] - 2026-11-22

### Security
- XTTS and Qwen clone archives carry `prompt.safetensors`, as Miso's have since #20. `GET /clones/{id}/download`
  writes it and `POST /clones/import` reads it with safetensors only. An uploaded archive used to reach
  `torch.load(weights_only=True)` (Qwen: with one class allowed), which on these images' torch 2.6 is
  GHSA-63cw-57p8-fm3p, code execution through an untrusted checkpoint (fixed in torch 2.10). An archive holding
  only a pickled `prompt.pt` is now refused unread (`422`): re-download clones from an engine on this version
  before moving them. Stored clones are unchanged (`prompt.pt`, written by the server). Qwen's archive keeps the
  speaker embedding's dtype (bfloat16 included) in its metadata (#6).

### Changed
- The XTTS, Qwen and Miso images pin every package to an exact version (#32), so a revision implies its library
  stack: `engines/xtts/constraints.txt` and `engines/qwen/constraints.txt` constrain every `pip install`, and
  `engines/miso/server-constraints.txt` the server packages Miso adds on top of `uv.lock`. The versions are the
  ones the published 0.1.0 images contain (XTTS: torch 2.6.0, coqui-tts 0.28.0, transformers 4.57.5; Qwen: torch
  2.6.0, qwen-tts 0.1.1, transformers 4.57.3), which #30's reproducibility measurement ran, so the audio doesn't
  change. torch is pinned without its `+cu124` label, so the `*_TORCH_INDEX_URL` build args still pick CPU or
  CUDA. `tests/test_repo_rules.py` fails an unconstrained install.
- docs/api.md says which clone id `/synthesise` takes (the full `voice_clone_id`,
  `voice_clones/<companion_id>/prompt.pt`; the bare id is a `422`), that a `voice_clone_id` wins over Qwen's
  `voice_description` (spoken by `base`), and lists `/health` `engine`'s exact values (`miso`, `xtts-v2`,
  `qwen-tts`, `whisper`), which each engine's health test now pins.

### Added
- `/health` `image.runtime` on every engine (#32): the versions of python, torch, CUDA and cuDNN (torch engines)
  and each engine's libraries (coqui-tts, qwen-tts, moshi, faster-whisper and ctranslate2, transformers, ...),
  read once from the running process. A revision doesn't fix the stack, so reproducibility claims compare
  `runtime` too. Whisper's `/health` gains `image` (`version`, `revision`, `runtime`), and its image now takes
  the release's `ECHO_VERSION`/`ECHO_REVISION` build args. `ImageIdentity.runtime` in the contract;
  `argus-echo check` prints it.
- `QWEN_TAG` picks the Qwen image's tag on its own (default `ECHO_TAG`). The published image bakes 0.6b, so a host
  running 1.7b builds it locally under its own tag while `ECHO_TAG` keeps pulling the published images for the
  other engines.

### Fixed
- Qwen: `voice_description` works with the Base model loaded (`TTS_LOAD_MODELS=both`, the default). It used to go
  to Base's `generate_voice_design`, which qwen-tts refuses on anything but its separate VoiceDesign model, so
  every designed-voice request failed (#31). A description now steers a built-in CustomVoice speaker as its
  instruction. qwen-tts ignores instructions on the 0.6B model, so there a `voice_description` is a `422` saying
  it needs 1.7B, rather than speaking an unchanged voice. The size is read from the loaded model, so a 1.7B
  custom_voice checkpoint counts. The response's `model` is now always `custom_voice` for it.
- Whisper decodes an MP4/M4A/MOV whose index (`moov`) comes after the audio, the default for ffmpeg and most
  recorders without faststart. Read from a pipe, the demuxer couldn't seek back to it, so anything past its
  read-ahead (a 2-minute AAC clip, say) was a `400` on `/transcribe` and `/transcriptions`. Those formats are now
  read from a private temporary file (0700 directory, deleted afterwards) with `-protocol_whitelist file` and
  `-enable_drefs 0`; everything else still goes through the pipe.

## [0.2.0] - 2026-11-22

### Added
- Whisper serves `POST /transcriptions`, transcription from a URL or base64, imported from agent-composer's
  whisper sidecar as `voice-stack/` retires (smk762/agent-composer#81): a JSON body with `audio_url` (fetched
  under argus-cortex's SSRF policy, capped as it streams, `STT_AUDIO_URL_ALLOWED_HOSTS` for trusted internal
  hosts, redirects off by default) or `audio_base64`,
  and composer's `{text, language, duration_seconds, confidence}` back. Silero VAD drops silence before
  Whisper runs (`STT_VAD_FILTER`, default on, as composer did; `/transcribe` is unchanged), and audio other than
  WAV/FLAC is decoded with ffmpeg, now in the image, reading only from a pipe and only through a demuxer in
  `STT_INPUT_FORMATS` (`none`: WAV/FLAC only). Models: `TranscriptionsRequest`, `TranscriptionsResult`.
- Whisper's `POST /transcribe` decodes any format in `STT_INPUT_FORMATS` through the same ffmpeg path (a browser's
  webm/opus recording, which agent-composer's rag-chat forwards as is, used to be a `400`), and takes `language` as
  a query parameter too (`?language=en`, as composer's sidecar did; the form field wins). WAV and FLAC still go
  through `open_audio` (smk762/agent-composer#81).
- `gpu-tenant.yaml` gives Qwen a `vram_mb` (4800): Qwen3-TTS 1.7b with CustomVoice only, measured on an 8 GB
  RTX 4060 (dragon), CUDA context included. Generating stays inside the loaded footprint; evict and unload leave
  only the ~150 MB CUDA context (#6). Base and 0.6b are still to measure.
- Compose passes `QWEN_LOAD_MODELS` (`TTS_LOAD_MODELS`, default `both`) and `QWEN_DEFAULT_SPEAKER`
  (`TTS_DEFAULT_SPEAKER`) through to the Qwen engine; `custom_voice` roughly halves its VRAM when cloning isn't
  needed.
- XTTS synthesis requests take an optional `device: "cpu"` (new optional contract field; Miso and Qwen ignore
  it): the model is used where it is and never promoted to the GPU. `/synthesise` returns `device` and
  `/synthesise/stream` sends `X-XTTS-Device`. While CPU work holds a lease the model isn't moved; GPU requests
  that arrive then join it on the CPU. Ported from agent-composer#80 (part of agent-composer#81).
- XTTS and Qwen load fine-tuned checkpoints (#10): `POST /admin/load {"checkpoint": "<name>"}` (admin bearer)
  loads a directory under `XTTS_CHECKPOINT_ROOT` / `TTS_CHECKPOINT_ROOT` (compose: `XTTS_CHECKPOINT_ROOT` and
  `QWEN_CHECKPOINT_ROOT` on the host, mounted read-only at `/checkpoints`), resolved with argus-cortex `safe_join`.
  `400` for a name that escapes the root, `404` missing, `422` not this engine's format, `409` while a request
  holds the model, `500` for a failed load (nothing stays loaded; stock is selected). `{"checkpoint": null}` loads
  stock, and `/admin/unload` returns to stock; the idle unload keeps the checkpoint. A Qwen checkpoint replaces the
  model its `tts_model_type` names (`base` or `custom_voice`). What a checkpoint directory must hold:
  docs/xtts.md and docs/qwen.md.
- `/health` `weights` (XTTS, Qwen): the selected checkpoint (or `null` for stock) and `{name, sha256, bytes}` for
  every file the last load read, stock included, hashed once per load in its worker thread.
- `/health` `image` (Miso, XTTS, Qwen): `{version, revision}` baked into each engine image as build args
  (`ECHO_VERSION`, `ECHO_REVISION`), which the release workflow now passes; `null` for a local build. A container
  can't read its own digest.
- Optional `seed` on `SynthesiseRequest` (contract and every engine, `0` to `2**32 - 1`): seeds python, numpy and
  torch (CPU and CUDA) per request. XTTS and Qwen run a seeded generation alone, so no concurrent request draws
  from the RNG in between; Qwen's stream seeds sentence *i* with `seed + i`. `/synthesise` echoes `seed`.
  docs/api.md#reproducibility says per engine and route what it makes reproducible (streams included) and why
  it is expected rather than guaranteed on CUDA.
- Per-utterance weights fingerprint (XTTS, Qwen): a sha256 over the sorted `name:sha256` lines of the loaded files
  (recipe and worked example in docs/api.md#weights-fingerprint), computed once per load. `/synthesise` returns
  `checkpoint` and `weights_fingerprint`; `/synthesise/stream` sends `X-Echo-Checkpoint` (percent-encoded, empty
  for stock) and `X-Echo-Weights`, both read under the request's lease (`/admin/load` is `409` until it ends).
  Qwen reports the slot that spoke it (`model` / `X-Echo-Model`: `base` or `custom_voice`) and that slot's
  fingerprint, and `/health` `weights` adds `fingerprint` and, on Qwen, `models` (per-slot checkpoint and
  fingerprint). An evict and re-promote keeps them; an idle reload re-hashes to the same fingerprint. Miso reports
  no fingerprint.
- `argus-echo check` reports the image identity and the loaded checkpoint with its file hashes when `/health` has
  them (read-only: it never calls `/admin/load`). The contract adds `LoadCheckpointRequest`, `Weights`,
  `WeightFile`, `ImageIdentity`, `SEED_MAX` and `LOAD_PATH`.

### Fixed
- XTTS: a GPU promotion that fails moves the weights back to the CPU and empties the CUDA cache, so the state
  never says `cpu` with weights partly on CUDA. A CUDA out-of-memory there runs the request on the CPU
  (`XTTS_CPU_FALLBACK=1`, default) or answers `503` with the reason and `Retry-After` (`XTTS_OOM_RETRY_AFTER_S`,
  default 30). It used to surface as a bare 500, because the promotion runs inside the lease, outside the
  handler's error handling. A preload that hits the same leaves the model on the CPU instead of failing startup.
  After a promotion runs out of memory, XTTS tries no other for `XTTS_OOM_RETRY_AFTER_S`, so a full GPU no longer
  costs every request a ~2 GB move toward it and back under the manager's lock. `/admin/wake` still tries at once.
- XTTS `/analyze-clips` and `/clone-voice` answer a GPU with no room with the same `503`, reason and
  `Retry-After` as the other routes, not the old `503 GPU OOM` (#35).
- XTTS, Qwen: a request waiting while a seeded generation holds the sampler waits on a generation thread
  (`XTTS_GENERATION_THREADS`, `TTS_GENERATION_THREADS`, default 8), not in the pool the rest of the engine's
  work shares, and gives up with `503` after `XTTS_RNG_WAIT_S` / `TTS_RNG_WAIT_S` (default 60 s). Many waiting
  requests used to fill that pool and stall clone, latent and upload work for everyone. A seeded XTTS stream waits
  before its `200`, generates nothing if its client left while it waited, and ends after `XTTS_RNG_WAIT_S` with no
  reads instead of holding the sampler for the full 300 s stall timeout.
- XTTS, Qwen: a checkpoint that fails to reload after an idle unload is dropped and stock is selected, as a failed
  `/admin/load` already did. Every request used to keep retrying the broken directory until an admin stepped in.
- Qwen: a GPU/CPU move that fails (and frees the models) clears `/health`'s `weights`, which kept reporting a
  fingerprint for weights no longer loaded.
- Whisper: at most `STT_MAX_DECODES` (default 2) requests decode at once, across `/transcribe` and
  `/transcriptions` (whose fetch counts too); the rest queue for `STT_QUEUE_TIMEOUT_S`, then `503`. Nothing used to
  bound the downloads, base64 bodies and ffmpeg processes in flight. A WAV or FLAC that `open_audio` refuses (a
  sample rate it doesn't take) is decoded by ffmpeg instead of answering `400`. A test now triggers each argus-cortex fetch-failure message that sorts a failed
  `audio_url` into `502`/`413`/`400`, so a reworded message fails CI.

## [0.1.0] - 2026-11-22

### Added
- Miso `/clone-voice` fills an empty `reference_text` from the STT engine named by `MISO_STT_URL` (#13): each
  stored clip goes to `POST /transcribe` (with the new `language` form field) within `MISO_STT_TIMEOUT_S`
  (default 60), and `meta.json` records `reference_text_source` (`request`, `stt` or null) and
  `reference_text_stt`. An STT failure refuses the clone (502/503/504) instead of storing it without a transcript.
  `MISO_WHISPER_URL` is read as the old name.
- Speech to text (#4): the `whisper` engine (faster-whisper, Whisper large-v3-turbo, weights pinned by commit) on
  port 8144 with `POST /transcribe` and a VAD-endpointed `WS /transcribe/stream`, its Compose profile, image and
  `gpu-tenant.yaml` resident (3000 MB). The `stt` contract is `argus_echo.contract.stt`; docs/api.md and
  docs/whisper.md (model comparison with Parakeet).
- `argus_echo.contract` is a package with one module per capability (`tts`, `stt`); `from argus_echo.contract
  import ...` keeps working. `argus-echo check` runs only the suites an engine's `/health` `capabilities` name
  (none means `tts`), and `--transcribe` posts a bundled public-domain clip to an `stt` engine.
- Engines salvaged into one repo: Miso TTS 8B (from smk762/voluptas `MisoTTS/`), XTTS-v2 and Qwen3-TTS (from
  smk762/agent-composer `voice-stack/`), and the Wyoming TTS bridge.
- `compose.yaml` with a profile per engine, published on `ECHO_BIND` (loopback by default) at 8140–8142 and
  10240–10241.
- One S3 bucket per engine by default (`voice-miso`, `voice-xtts`, `voice-qwen`): the engines store clones under
  the same keys in different formats.
- `argus_echo.contract` (shared request fields, PCM stream headers) and `argus-echo check <url>`.
- `gpu-tenant.yaml` for argus-iris; docs for the shared contract, each engine, and voice cloning.

### Changed
- Evicting Qwen to the CPU left its speech tokenizer (the codec, one per loaded model) on the GPU: qwen-tts attaches it
  as a plain attribute, which `Module.to()` never reaches. It now moves with the model, and Qwen and XTTS clear
  cuBLAS's workspaces before `empty_cache()`, so an evicted engine holds only its CUDA context. Measured on an RTX
  3090: Qwen 0.6B CustomVoice evicted 776 → 322 MB, XTTS 336 → 314 MB. `/health`'s `gpu.cuda_context` says whether
  a context is held (#22).
- XTTS and Qwen refuse to start when `S3_ENDPOINT_URL` is not an http(s) URL or `S3_BUCKET_NAME` is empty, instead
  of failing each `/synthesise` after rendering (#22).
- Miso's `/synthesise` and `/synthesise/stream` answer `422` for a `language` other than `en` (or a region of it,
  `en-US`, `en_GB`) instead of mispronouncing it (#6).
- Miso clone archives (`GET /clones/{id}/download`, `POST /clones/import`) carry the prompt as
  `prompt.safetensors` (tensors, with speaker/sample_rate/ref_text in its metadata header) instead of a pickled
  `prompt.pt`. Import never unpickles an upload: `torch.load(weights_only=True)` on the unauthenticated import
  route was remote code execution on Miso's torch 2.4 (CVE-2025-32434). An archive holding only `prompt.pt` is
  refused with `422`; re-export it from a current engine. Stored clones keep loading and download as safetensors.
- Every engine's `/admin/*` uses argus-cortex's `bearer`: closed (503) while `ARGUS_ADMIN_TOKEN` is unset, unless
  `ARGUS_ADMIN_INSECURE=1`. Miso was open when unset in voluptas.
