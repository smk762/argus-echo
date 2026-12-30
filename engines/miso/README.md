# argus-echo — Miso TTS 8B engine

HTTP TTS engine wrapping [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS) behind the argus-echo `tts`
contract (`miso_server.py`).

- **Configuration and storage:** [docs/miso-config.md](../../docs/miso-config.md)
- **HTTP API and streaming:** [docs/miso-api.md](../../docs/miso-api.md)
- **Voice cloning and migration:** [docs/voice-cloning.md](../../docs/voice-cloning.md)
- **Run with Compose:** `docker compose --profile miso up -d miso` (see `compose.yaml` in the repo root)

Upstream model code (`models.py`, `moshi_compat.py`, `watermarking.py`, patched `generator.py`) is vendored from
MisoLabs/MisoTTS and locked by `pyproject.toml` / `uv.lock`.
