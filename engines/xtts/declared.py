"""The settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. ``XTTS_MODEL``, ``XTTS_WEIGHTS_DIR`` and ``XTTS_CHECKPOINT_ROOT``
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


def _xtts(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"XTTS_{name}"), help, default=default, aliases=(f"XTTS_{name}",))


DEVICE = _xtts("DEVICE", "Torch device.", "cuda:0")
PRELOAD = _xtts("PRELOAD", "1 loads the model at startup.", "0")
KEEP_ALIVE_GPU = _xtts("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU. Negative: never.", "120")
KEEP_ALIVE_CPU = _xtts("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM. Negative: never.", "600")
CPU_FALLBACK = _xtts("CPU_FALLBACK", "No room on the GPU: 1 runs the request on the CPU, 0 answers 503.", "1")
OOM_RETRY_AFTER_S = _xtts(
    "OOM_RETRY_AFTER_S", "Retry-After on that 503, and how long no other promotion is tried.", "30"
)
USE_DEEPSPEED = _xtts("USE_DEEPSPEED", "1 uses DeepSpeed inference.", "0")
TEMPERATURE = _xtts("TEMPERATURE", "Default sampling temperature.", "0.7")
STREAM_CHUNK_SIZE = _xtts("STREAM_CHUNK_SIZE", "GPT tokens per streamed audio chunk.", "20")
RNG_WAIT_S = _xtts(
    "RNG_WAIT_S", "Seconds a generation waits for the sampler while a seeded one holds it; 0 waits for ever.", "60"
)
GENERATION_THREADS = _xtts("GENERATION_THREADS", "Threads that run generations.", "8")
PREPROCESS = _xtts("PREPROCESS", "0 skips all reference-clip preprocessing.", "1")
PREPROCESS_VAD = _xtts("PREPROCESS_VAD", "1 trims non-speech.", "1")
PREPROCESS_SR = _xtts("PREPROCESS_SR", "Sample rate clips are resampled to.", "24000")
PREPROCESS_LUFS = _xtts("PREPROCESS_LUFS", "Loudness target.", "-23.0")
PREPROCESS_HIGHPASS_HZ = _xtts("PREPROCESS_HIGHPASS_HZ", "High-pass cutoff.", "85")
PREPROCESS_HIGHPASS_ORDER = _xtts("PREPROCESS_HIGHPASS_ORDER", "High-pass order.", "4")
PREPROCESS_MAX_SECONDS = _xtts("PREPROCESS_MAX_SECONDS", "Longest clip kept.", "30")
PREPROCESS_VAD_PAD = _xtts("PREPROCESS_VAD_PAD", "Seconds kept around speech.", "0.1")
PREPROCESS_DENOISE = _xtts("PREPROCESS_DENOISE", "1 removes stationary noise.", "1")
PREPROCESS_DENOISE_PROP = _xtts("PREPROCESS_DENOISE_PROP", "How much of that noise is removed, 0-1.", "0.75")
PREPROCESS_DENOISE_SNR_DB = _xtts("PREPROCESS_DENOISE_SNR_DB", "Denoise only below this SNR.", "30")
GPT_COND_LEN = _xtts("GPT_COND_LEN", "Seconds of reference audio the conditioning latent draws on.", "30")
GPT_COND_CHUNK_LEN = _xtts("GPT_COND_CHUNK_LEN", "Chunk length for that conditioning.", "4")
MAX_REF_LEN = _xtts("MAX_REF_LEN", "Longest reference used, in seconds.", "30")
ANALYZE_THRESHOLD = _xtts("ANALYZE_THRESHOLD", "/analyze-clips score below which a clip is left out by default.", "60")
MAX_CLIPS = _xtts("MAX_CLIPS", "Most clips per /clone-voice or /analyze-clips.", "16")
CLIP_MAX_BYTES = _xtts("CLIP_MAX_BYTES", "Largest clip.", "16777216")

SETTINGS = (
    API_TOKEN,
    CLONE_TOKENS,
    CLONE_INSECURE,
    REQUIRE_CONSENT,
    DEVICE,
    PRELOAD,
    KEEP_ALIVE_GPU,
    KEEP_ALIVE_CPU,
    CPU_FALLBACK,
    OOM_RETRY_AFTER_S,
    USE_DEEPSPEED,
    TEMPERATURE,
    STREAM_CHUNK_SIZE,
    RNG_WAIT_S,
    GENERATION_THREADS,
    PREPROCESS,
    PREPROCESS_VAD,
    PREPROCESS_SR,
    PREPROCESS_LUFS,
    PREPROCESS_HIGHPASS_HZ,
    PREPROCESS_HIGHPASS_ORDER,
    PREPROCESS_MAX_SECONDS,
    PREPROCESS_VAD_PAD,
    PREPROCESS_DENOISE,
    PREPROCESS_DENOISE_PROP,
    PREPROCESS_DENOISE_SNR_DB,
    GPT_COND_LEN,
    GPT_COND_CHUNK_LEN,
    MAX_REF_LEN,
    ANALYZE_THRESHOLD,
    MAX_CLIPS,
    CLIP_MAX_BYTES,
)
