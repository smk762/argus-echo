# Adding an engine

Every echo engine is its own server, environment and image, but they share a skeleton. Copy the parts below from
**[engines/whisper/](../engines/whisper/)**, the newest engine and the closest to current conventions, rather than
from whichever engine is nearest in kind. Each item names where whisper does it.

A **hosted** engine, one that relays to a remote API and runs no model, skips the model manager, the admin routes,
broker registration and `gpu-tenant.yaml`. It still serves `/health` as `ResidentHealth`, with `model_state: "cpu"`
when it can serve and `"error"` when it can't. [engines/grok/](../engines/grok/) is the example
([grok.md](grok.md)).

## The server (`engines/<engine>/<engine>_server.py`)

- [ ] **One FastAPI app listening on `8031`** inside the container. A module docstring lists the routes, the GPU
      lifecycle and every env var with its default (`stt_server.py`, top of file).
- [ ] **Its own env prefix** (`STT_*` for whisper; `MISO_*`, `XTTS_*`, `TTS_*` for the others). Compose maps the
      operator-facing names (`WHISPER_*`) onto it.
- [ ] **The contract for each capability it serves**, exactly as docs/api.md and
      `src/argus_echo/contract/<capability>.py` state it. A new capability needs its contract module, its docs/api.md
      section and its `argus-echo check` suite first ([#2](https://github.com/smk762/argus-echo/issues/2)).
- [ ] **`GET /health` is argus-cortex `ResidentHealth` and `ServiceHealth`**, served by
      `argus_cortex.service.install_health(app, service="argus-echo", version=ECHO_VERSION, build=ECHO_REVISION,
      capabilities=CAPABILITIES, checks={"model": ...}, extra=_health_fields, check_ttl_s=0)`: top-level
      `model_state`, `busy` (a bool), `idle_s`, and a memory-only `gpu` block, plus `engine`, `model`, `device` and
      **`capabilities`**, and `languages` (plus `honoured_fields` on a TTS engine; docs/api.md, Health)
      (`_health_fields()`, `_gpu_block()`). A failed load is `status: degraded`, still `200`
      (argus-iris raises on anything else). `503 {"status": "loading"}` while loading, answered by
      `app.add_middleware(argus_cortex.server.UnreadyHealth, check=_health_unready)`, not by `readiness=`.
- [ ] **A model manager**: `unloaded -> loading -> gpu <-> cpu -> unloaded`. Work holds a lease for its whole run;
      evict and unload wait for leases to drop; keep-alive timers demote GPU to RAM, then free it; a negative
      keep-alive pins that stage; a load runs shielded so a cancelled request can't strand `loading`
      (`ModelManager`).
- [ ] **Admin routes** `POST /admin/{evict,unload,wake}` behind
      `argus_cortex.auth.admin_bearer(listen_host=...)` reading `UVICORN_HOST` (the image sets it, and passes no
      `--host`): **closed (503) when the token is unset**, with no hand-written opt-out. A busy model
      answers `409` (`_require_admin`, `admin_*`). Log a warning at startup when the token is unset.
- [ ] **Callers through `argus_cortex.server.api_token`**, on the app: `ARGUS_ECHO_API_TOKEN`, open without it only while
      `published_on_loopback(...)`, exempting the routes that take another token. Clone routes take
      `argus_cortex.auth.consumer_bearer`. Copy the setup from `engines/whisper/` or, with clones, `engines/qwen/`;
      `tests/test_repo_rules.py` checks it is the same in each.
- [ ] **Uploads through `argus_cortex.limits`** (`read_upload`, and `open_audio` for audio): byte, format, channel,
      rate and duration caps are checked before decoding (`transcribe()`).
- [ ] **Request body cap through `argus_cortex.server.BodyCap`** (`app.add_middleware(BodyCap, path_caps=...,
      methods=("POST",), error_key="error")`): caps every POST upload/request route before FastAPI spools multipart
      uploads or parses JSON. Do not define a local body-cap middleware (`tests/test_repo_rules.py` checks).
- [ ] **Bounded concurrency**: a semaphore sized by an env var and a bounded queue wait that answers
      `503` + `Retry-After` (`_slots`, `run_transcription`). Out of memory is a retryable `503`.
- [ ] **Never import `argus_echo`** (the engine's environment doesn't have it; `tests/test_repo_rules.py` checks).
      Talking to another engine is a small httpx client with a bounded timeout, URL from env only.
- [ ] **Storage**: if the engine keeps clones or output, it gets its own bucket (`<ENGINE>_S3_BUCKET` in compose,
      checked distinct by `tests/test_repo_rules.py`), no default credentials, and anything kept is stated in the
      engine's docs. Whisper keeps nothing.

## Environment and image

- [ ] `requirements.txt` (what the image installs) and `requirements-test.txt` (what CI installs: the server's
      imports minus the heavy model libraries, which the tests fake). Miso, with a vendored model, locks its own
      `pyproject.toml` / `uv.lock` instead.
- [ ] A `Dockerfile` from a slim Python base **pinned by digest** (`FROM python:3.13-slim@sha256:...`, enforced by
      `test_every_engine_image_pins_its_base_by_digest`): weights **pinned to a commit** and baked in, the VRAM cap set
      in the environment, `EXPOSE 8031`, `uvicorn <module>:app --port 8031`. Name the licences in a header comment.

## Tests (`engines/<engine>/tests/`)

- [ ] A fake backend so no model, GPU or weights are needed (whisper's fake model and fake VAD).
- [ ] `test_health`: `/health` validates as `ResidentHealth`, names its capabilities, and lists `languages` that its
      own normaliser accepts.
- [ ] Admin routes closed without a token, open with it, 409 while busy.
- [ ] Upload caps refuse before the model loads.
- [ ] The manager: leases block eviction, keep-alive demotes then frees, a failed load lands in `error`.
- [ ] Lint: the root config's full rules (`uvx ruff@0.15.16 check .` and `uvx ruff@0.15.16 format --check .` from the engine's directory, as whisper and wyoming do). Add the directory to `make lint`/`make format`; don't add it to `pyproject.toml`'s exclude list or `engines.yml`'s errors-only list.

## Wiring

- [ ] **`compose.yaml`**: a profile named after the engine, `ports: "${ECHO_BIND:-127.0.0.1}:${<ENGINE>_PORT:-81xx}:8031"`,
      the env mapping, `ARGUS_GPU_BROKER_URL`/`ARGUS_GPU_BROKER_TOKEN`,
      the `gpu-tenant.yaml` mount at `/app/gpu-tenant.yaml`, the shared `*health` healthcheck and `*gpu` blocks.
      Pass `ARGUS_ADMIN_TOKEN` through with no value (`VAR:`), never `${VAR:-}`:
      an unset host variable must stay unset so the suite file can fill it. Declare the engine's host variables in
      `src/argus_echo/settings.py`, which generates `.env.example` (`tests/test_settings.py` compares it with compose).
- [ ] **`declared.py`** beside the server, with the access settings it reads (copy whisper's, or xtts's for a TTS
      engine), copied into the image. Name the engine's own new variables `ARGUS_ECHO_<ENGINE>_<NAME>` there too.
- [ ] **Broker registration**: the lifespan wraps its body in
      `async with aregistered(coordinator_from_env()):` (`argus_cortex.gpu`, with cortex's `[remote,yaml]` extras),
      and a `test_broker_registration` like whisper's.
- [ ] **`gpu-tenant.yaml`**: a resident with the **measured** peak `vram_mb` (say how it was measured in a comment),
      `health_path`, `unload_path`, `evict_path`, `warm_path`, `admin_auth: true`.
- [ ] **CI**: the engine in `.github/workflows/engines.yml`'s test matrix and the `compose` job's profile loop, and in
      `release.yml`'s image matrix (`ghcr.io/smk762/argus-echo-<engine>`).
- [ ] **Docs**: `docs/<engine>.md` (model choice, licences, VRAM, settings), its column or section in docs/api.md,
      the README engine list, CLAUDE.md's Layout, a row in INVARIANTS.md for each new rule a check enforces (or in
      CLAUDE.md's "Must never happen (gaps)" until one does), and echo's row in argus-cortex's SUITE.md (a PR in
      the same release).
- [ ] **Check it live**: `argus-echo check http://127.0.0.1:<port>` passes for every capability it advertises.
