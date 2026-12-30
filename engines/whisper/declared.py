"""The settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from.

``STT_*`` is the old name inside the container; compose and ``.env`` called the same settings ``WHISPER_*``.
``STT_MODEL``, ``STT_MODEL_REVISION`` and ``STT_MODEL_PATH`` keep their names: the image sets them to say what it holds.
"""

from __future__ import annotations

from argus_cortex.settings import Setting, service_env

API_TOKEN = Setting(
    service_env("echo", "API_TOKEN"),
    "Caller bearer for the writes no other token covers. Unset: open on a loopback bind, closed off it.",
    aliases=("ECHO_API_TOKEN",),
    secret=True,
)


def _stt(name: str, help: str, default: str | None = None) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"WHISPER_{name}"), help, default=default, aliases=(f"STT_{name}",))


DEVICE = _stt("DEVICE", "cuda or cpu.", "cuda")
PRELOAD = _stt("PRELOAD", "1 loads the model at startup.", "0")
KEEP_ALIVE_GPU = _stt("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU.", "300")
KEEP_ALIVE_CPU = _stt("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM.", "600")
BEAM_SIZE = _stt("BEAM_SIZE", "Beam search width.", "5")
MAX_UPLOAD_MB = _stt("MAX_UPLOAD_MB", "Largest upload.", "50")
MAX_SECONDS = _stt("MAX_SECONDS", "Longest audio in one request.", "600")
QUEUE_TIMEOUT_S = _stt("QUEUE_TIMEOUT_S", "Seconds a request waits for its turn.", "30")
STREAM_MAX_SESSIONS = _stt("STREAM_MAX_SESSIONS", "Live streams at once.", "4")
VAD_FILTER = _stt("VAD_FILTER", "1 runs the VAD pre-filter on /transcriptions.", "1")
AUDIO_URL_ALLOWED_HOSTS = _stt(
    "AUDIO_URL_ALLOWED_HOSTS", "Hosts audio_url may name although they resolve to a private address.", ""
)
AUDIO_URL_MAX_REDIRECTS = _stt("AUDIO_URL_MAX_REDIRECTS", "Redirects an audio_url fetch follows.", "0")
DOWNLOAD_TIMEOUT = _stt("DOWNLOAD_TIMEOUT", "Seconds for the audio_url download.", "30")
INPUT_FORMATS = _stt(
    "INPUT_FORMATS",
    "ffmpeg demuxers for audio that isn't WAV or FLAC; none refuses it.",
    "wav,w64,mp3,ogg,flac,webm,matroska,mp4,m4a,aac,aiff,caf,amr,au",
)
DECODE_TIMEOUT = _stt("DECODE_TIMEOUT", "Seconds ffmpeg may take.", "120")
COMPUTE_TYPE = _stt("COMPUTE_TYPE", "CTranslate2 compute type. Unset: float16 on cuda, int8 on cpu.")
CONCURRENCY = _stt("CONCURRENCY", "Transcriptions run at once.", "1")
MAX_DECODES = _stt("MAX_DECODES", "Requests that may decode at once.", "2")
STREAM_MIN_SILENCE_MS = _stt("STREAM_MIN_SILENCE_MS", "Silence that ends an utterance.", "600")
STREAM_MAX_UTTERANCE_S = _stt("STREAM_MAX_UTTERANCE_S", "Longest utterance.", "30")
STREAM_PARTIAL_S = _stt("STREAM_PARTIAL_S", "Seconds of speech between partials; 0 sends none.", "1.0")
VAD_THRESHOLD = _stt("VAD_THRESHOLD", "Silero speech probability.", "0.5")

SETTINGS = (
    API_TOKEN,
    DEVICE,
    PRELOAD,
    KEEP_ALIVE_GPU,
    KEEP_ALIVE_CPU,
    BEAM_SIZE,
    MAX_UPLOAD_MB,
    MAX_SECONDS,
    QUEUE_TIMEOUT_S,
    STREAM_MAX_SESSIONS,
    VAD_FILTER,
    AUDIO_URL_ALLOWED_HOSTS,
    AUDIO_URL_MAX_REDIRECTS,
    DOWNLOAD_TIMEOUT,
    INPUT_FORMATS,
    DECODE_TIMEOUT,
    COMPUTE_TYPE,
    CONCURRENCY,
    MAX_DECODES,
    STREAM_MIN_SILENCE_MS,
    STREAM_MAX_UTTERANCE_S,
    STREAM_PARTIAL_S,
    VAD_THRESHOLD,
)
