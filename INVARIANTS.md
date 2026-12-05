# Invariants — argus-echo

What must never happen in this repo, and the check that catches it. A change that breaks a row fails the check named
there. CLAUDE.md keeps what no check catches, including rules still waiting for one ("Must never happen (gaps)").

| Never | Enforced by |
|---|---|
| A new suite-rule violation (argus-ci's lint catalogue) | CI `suite-rules` job; `.suite-rules-baseline.json` may only shrink |
| A CLAUDE.md without the argus-suite block | CI `suite` job (argus-ci suite-check) |
| An engine's `/admin/*` open while `ARGUS_ADMIN_TOKEN` is unset, unless `ARGUS_ADMIN_INSECURE=1` | `engines/miso/test_admin_uploads.py`; xtts/qwen admin tests (CI `engines`) |
| A `/health` that isn't argus-cortex `ResidentHealth` and `ServiceHealth`, that doesn't name the engine's capabilities, that drops a field it had, or whose `503` bodies change (`loading`, Miso's `stuck`, XTTS's `gpu_error`, which argus-proof reads) | each engine's `test_health` (`engines/miso/test_health.py`, `engines/{xtts,qwen}/tests/test_health.py`, `engines/whisper/tests/test_stt_server.py`; CI `engines`); `argus-echo check` against a running engine |
| Two engines sharing an S3 bucket (clone keys collide, formats differ) | `tests/test_repo_rules.py::test_no_two_engines_share_an_s3_bucket` (distinct `S3_BUCKET_NAME` defaults and variables in `compose.yaml`) |
| An engine importing `argus_echo` (their environments conflict) | `tests/test_repo_rules.py::test_no_engine_imports_argus_echo` |
| `check` sending TTS requests to an engine that advertises only `stt` | `tests/test_stt.py::test_an_stt_engine_gets_no_tts_checks_and_a_read_only_check_loads_nothing` |
| An STT upload decoded before its byte, format and duration caps (it goes through `argus_cortex.limits.open_audio`) | `engines/whisper/tests/test_stt_server.py` (`test_upload_over_the_cap_is_413_and_never_loads`, `test_not_wav_or_flac_is_400`, `test_audio_over_the_duration_cap_is_413`) |
| `gpu-tenant.yaml` that iris would refuse | CI `engines` / `gpu-tenant` job |
| An engine container without the `argus.peer` labels (`miso`, `xtts`, `tts` for Qwen, `whisper`, `grok`), a labelled Wyoming bridge or one without its `# nosemgrep: service-peer-label` mark | `tests/test_repo_rules.py` (`test_every_engine_container_carries_the_discovery_labels`, `test_a_wyoming_bridge_is_not_labelled_as_a_peer`) |
| An engine container without the suite settings directory (`/etc/argus` mounted read-only and `group_add: ["8120"]`), a single-file `suite.env` mount in `compose.yaml`, or a `compose.suite.yaml` that does more than swap that directory's source | `tests/test_repo_rules.py::test_every_engine_mounts_the_suite_directory` |
| A GPU engine that doesn't register `gpu-tenant.yaml` with iris when `ARGUS_GPU_BROKER_URL` is set, or that registers (or waits on a broker) when it isn't | each engine's `test_broker_registration` (CI `engines`) |
| A demote to the CPU that leaves model weights or allocator cache on the GPU (qwen-tts's speech tokenizer, cuBLAS's workspace) | `engines/qwen/tests/test_gpu_residue.py`, `engines/xtts/tests/test_gpu_residue.py` (fakes; the real-GPU figures are in #22's PR) |
| An engine that synthesises with `enable_text_splitting=True` without spaCy in its image (coqui-tts doesn't declare it, so every utterance over the language's character limit fails) | `tests/test_repo_rules.py::test_an_engine_that_splits_text_installs_spacy` |
| An XTTS, Qwen or Miso image install that resolves a package version at build time (every pip/uv install takes `-c` an exact-pin file: `constraints.txt`, Miso's `server-constraints.txt` beside `uv.lock`) | `tests/test_repo_rules.py::test_every_image_install_is_pinned_to_exact_versions` |
| The xAI API key in a log line, an error body or `/health`, or sent anywhere but `GROK_API_BASE` (no redirects) | `engines/grok/tests/test_grok_server.py::test_the_key_is_never_logged_or_returned` (CI `engines`) |
| The hosted Grok engine claiming GPU memory: an iris resident, broker registration or `/admin/*` lifecycle routes | `engines/grok/tests/test_grok_server.py::test_the_engine_takes_no_gpu_and_registers_with_no_broker` |
| An engine that starts with an S3 configuration it can't use (empty or non-http endpoint, no bucket, no credentials) | `engines/xtts/tests/test_gpu_residue.py::test_an_empty_or_unusable_endpoint_is_refused_at_startup`, `engines/qwen/tests/test_gpu_residue.py::S3EndpointRefusedAtStartupTest`; `engines/miso/test_storage_safety.py` (`S3CredentialsTest`) |
