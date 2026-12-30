"""The settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. ``TTS_MODEL_SIZE``, ``TTS_MODEL_REVISION_*`` and ``TTS_CHECKPOINT_ROOT``
keep their names (the image or compose's mount sets them) and are read by name in its server, like the ``S3_*`` ones.
"""

from __future__ import annotations

from argus_cortex.settings import Setting, service_env

API_TOKEN = Setting(
    service_env("echo", "API_TOKEN"),
    "Caller bearer for the writes no other token covers. Unset: open on a loopback bind, closed off it.",
    aliases=("ECHO_API_TOKEN",),
    secret=True,
)
CLONE_TOKENS = Setting(
    service_env("echo", "CLONE_TOKENS"),
    "`consumer:token` pairs for the clone routes. Unset: those routes are closed.",
    aliases=("ECHO_CLONE_TOKENS",),
    secret=True,
)
CLONE_INSECURE = Setting(
    service_env("echo", "CLONE_INSECURE"),
    "1, true or yes opens the clone routes while no consumer token is set, on a loopback bind only.",
    aliases=("ECHO_CLONE_INSECURE",),
)
REQUIRE_CONSENT = Setting(
    service_env("echo", "REQUIRE_CONSENT"),
    "1, true or yes refuses a clone that names no consent_id.",
    aliases=("ECHO_REQUIRE_CONSENT",),
)


def _qwen(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"QWEN_{name}"), help, default=default, aliases=(f"TTS_{name}",))


DEVICE = _qwen("DEVICE", "Torch device.", "cuda:0")
LOAD_MODELS = _qwen("LOAD_MODELS", "both, custom_voice or base.", "both")
DEFAULT_SPEAKER = _qwen("DEFAULT_SPEAKER", "Speaker for a request that names none.", "")
PRELOAD = _qwen("PRELOAD", "1 loads the model at startup.", "0")
KEEP_ALIVE_GPU = _qwen("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU. Negative: never.", "120")
KEEP_ALIVE_CPU = _qwen("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM. Negative: never.", "600")
RNG_WAIT_S = _qwen(
    "RNG_WAIT_S", "Seconds a generation waits for the sampler while a seeded one holds it; 0 waits for ever.", "60"
)
GENERATION_THREADS = _qwen("GENERATION_THREADS", "Threads that run generations.", "8")
MAX_NEW_TOKENS = _qwen("MAX_NEW_TOKENS", "Codec-token cap per utterance; 0 sizes it from the text.", "0")
MAX_NEW_TOKENS_CEILING = _qwen("MAX_NEW_TOKENS_CEILING", "Upper bound on that automatic cap.", "1024")
MAX_CLIPS = _qwen("MAX_CLIPS", "Most clips per /analyze-clips.", "16")
CLIP_MAX_BYTES = _qwen("CLIP_MAX_BYTES", "Largest clip.", "16777216")
CLIP_MAX_SECONDS = _qwen("CLIP_MAX_SECONDS", "Longest clip.", "60")
ANALYZE_THRESHOLD = _qwen("ANALYZE_THRESHOLD", "/analyze-clips score below which a clip is not recommended.", "60")

SETTINGS = (
    API_TOKEN,
    CLONE_TOKENS,
    CLONE_INSECURE,
    REQUIRE_CONSENT,
    DEVICE,
    LOAD_MODELS,
    DEFAULT_SPEAKER,
    PRELOAD,
    KEEP_ALIVE_GPU,
    KEEP_ALIVE_CPU,
    RNG_WAIT_S,
    GENERATION_THREADS,
    MAX_NEW_TOKENS,
    MAX_NEW_TOKENS_CEILING,
    MAX_CLIPS,
    CLIP_MAX_BYTES,
    CLIP_MAX_SECONDS,
    ANALYZE_THRESHOLD,
)
