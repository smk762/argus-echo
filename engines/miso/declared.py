"""The settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. ``MISO_PORT``, ``MISO_DATA_DIR`` and
``MISO_TTS_TOKENIZER*`` keep their names (the image sets them) and are read by name, like the ``S3_*`` ones.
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


def _miso(name: str, help: str, default: str | None = None, *, secret: bool = False) -> Setting:  # noqa: A002
    return Setting(service_env("echo", f"MISO_{name}"), help, default=default, aliases=(f"MISO_{name}",), secret=secret)


MODEL = _miso("MODEL", "Hugging Face repo or path of the model.", "MisoLabs/MisoTTS")
DEVICE = _miso("DEVICE", "Torch device.", "cuda")
PRELOAD = _miso("PRELOAD", "1 loads the model at startup.", "0")
KEEP_ALIVE_GPU = _miso("KEEP_ALIVE_GPU", "Idle seconds before the model leaves the GPU. -1: never.", "300")
KEEP_ALIVE_CPU = _miso("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM. -1: for ever.", "0")
OOM_RETRY_AFTER_S = _miso("OOM_RETRY_AFTER_S", "Retry-After on a 503 for a CUDA OOM.", "30")
STORAGE_BACKEND = _miso("STORAGE_BACKEND", "local: files under MISO_DATA_DIR; s3: the S3_* bucket.", "local")
PUBLIC_URL = _miso("PUBLIC_URL", "Base of the audio_url the local backend returns.")
PUBLIC_HOST = _miso("PUBLIC_HOST", "Host of that URL when PUBLIC_URL is unset.")
# MISO_WHISPER_URL, older still, is not an alias: `off` here must beat it wherever each is set (stt_opt_in.py).
STT_URL = _miso("STT_URL", "Speech-to-text engine reference clips may be sent to. Unset or off: none (stt_opt_in.py).")
STT_TOKEN = _miso("STT_TOKEN", "Bearer for it. Unset: the caller token.", secret=True)
STT_TIMEOUT_S = _miso("STT_TIMEOUT_S", "Seconds to wait for each transcript.", "60")
TEMPERATURE = _miso("TEMPERATURE", "Default sampling temperature.", "0.9")
TOPK = _miso("TOPK", "Default top-k.", "50")
DEFAULT_SPEAKER = _miso("DEFAULT_SPEAKER", "Speaker id for a request that names none.", "0")
NUM_SPEAKERS = _miso("NUM_SPEAKERS", "How many ids GET /speakers lists.", "2")
MAX_AUDIO_MS = _miso("MAX_AUDIO_MS", "Longest utterance.", "30000")
MIN_WORDS_PER_S = _miso("MIN_WORDS_PER_S", "Slowest reading rate the length budget allows for.", "1.6")
LENGTH_PAD_S = _miso("LENGTH_PAD_S", "Seconds added to that budget.", "1.5")
FADE_IN_MS = _miso("FADE_IN_MS", "Fade at the start of an utterance; 0: none.", "5")
FADE_OUT_MS = _miso("FADE_OUT_MS", "Fade at its end; 0: none.", "30")
STREAM_FIRST_FRAMES = _miso("STREAM_FIRST_FRAMES", "Frames decoded before a stream's first chunk.", "5")
STREAM_DECODE_FRAMES = _miso("STREAM_DECODE_FRAMES", "Frames per later chunk.", "12")
CONTEXT_MAX_SEGMENTS = _miso("CONTEXT_MAX_SEGMENTS", "Most context segments in a request.", "2")
CONTEXT_MAX_SECONDS = _miso("CONTEXT_MAX_SECONDS", "Most context audio in a request.", "20")
REF_MAX_SECONDS = _miso("REF_MAX_SECONDS", "Reference audio kept per clone.", "20")
PREPROCESS = _miso("PREPROCESS", "0 skips the VAD trim of reference clips.", "1")
ANALYZE_THRESHOLD = _miso("ANALYZE_THRESHOLD", "/analyze-clips score at which a clip is recommended.", "60")
MAX_CLIP_MB = _miso("MAX_CLIP_MB", "Largest reference clip.", "50")
MAX_ARCHIVE_MB = _miso("MAX_ARCHIVE_MB", "Largest /clones/import zip.", "64")
MAX_CLIPS = _miso("MAX_CLIPS", "Most clips in one upload.", "10")
GEN_TIMEOUT_PAD_S = _miso("GEN_TIMEOUT_PAD_S", "Seconds a generation may take, plus the factor below.", "30")
GEN_TIMEOUT_FACTOR = _miso("GEN_TIMEOUT_FACTOR", "Times its audio budget.", "6")
LOCK_WAIT_S = _miso("LOCK_WAIT_S", "Seconds a request waits for the GPU; 0: for ever.", "120")
STREAM_STALL_S = _miso("STREAM_STALL_S", "Seconds a stream's client may read nothing.", "30")
STREAM_CHUNK_TIMEOUT_S = _miso("STREAM_CHUNK_TIMEOUT_S", "Seconds a stream may produce nothing.", "60")
STUCK_AFTER_S = _miso("STUCK_AFTER_S", "Seconds the GPU lock may be held; 0: worked out from the others.", "0")
STUCK_EXIT = _miso("STUCK_EXIT", "1 exits the process when stuck.", "1")

SETTINGS = (
    API_TOKEN,
    CLONE_TOKENS,
    CLONE_INSECURE,
    REQUIRE_CONSENT,
    MODEL,
    DEVICE,
    PRELOAD,
    KEEP_ALIVE_GPU,
    KEEP_ALIVE_CPU,
    OOM_RETRY_AFTER_S,
    STORAGE_BACKEND,
    PUBLIC_URL,
    PUBLIC_HOST,
    STT_URL,
    STT_TOKEN,
    STT_TIMEOUT_S,
    TEMPERATURE,
    TOPK,
    DEFAULT_SPEAKER,
    NUM_SPEAKERS,
    MAX_AUDIO_MS,
    MIN_WORDS_PER_S,
    LENGTH_PAD_S,
    FADE_IN_MS,
    FADE_OUT_MS,
    STREAM_FIRST_FRAMES,
    STREAM_DECODE_FRAMES,
    CONTEXT_MAX_SEGMENTS,
    CONTEXT_MAX_SECONDS,
    REF_MAX_SECONDS,
    PREPROCESS,
    ANALYZE_THRESHOLD,
    MAX_CLIP_MB,
    MAX_ARCHIVE_MB,
    MAX_CLIPS,
    GEN_TIMEOUT_PAD_S,
    GEN_TIMEOUT_FACTOR,
    LOCK_WAIT_S,
    STREAM_STALL_S,
    STREAM_CHUNK_TIMEOUT_S,
    STUCK_AFTER_S,
    STUCK_EXIT,
)
