"""The settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from.

``GROK_DATA_DIR`` keeps its name: the image sets it to the volume, and in ``.env`` it is the host directory mounted there.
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
SYNTHESIS_INSECURE = Setting(
    service_env("echo", "GROK_SYNTHESIS_INSECURE"),
    "1, true or yes opens billed synthesis while no consumer token is set, on a loopback bind only.",
    aliases=("GROK_SYNTHESIS_INSECURE",),
)


def _grok(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"GROK_{name}"), help, default=default, aliases=(f"GROK_{name}",))


API_BASE = _grok("API_BASE", "xAI's API; the key is sent here.", "https://api.x.ai/v1")
DEFAULT_VOICE = _grok("DEFAULT_VOICE", "Voice for a request that names none.", "eve")
MAX_CHARS = _grok("MAX_CHARS", "Longest text one request may send.", "5000")
DAILY_CHARS = _grok("DAILY_CHARS", "Most characters sent to xAI per UTC day, over every caller; 0: no limit.", "250000")
MAX_AUDIO_S = _grok("MAX_AUDIO_S", "Most audio /synthesise buffers from xAI.", "1800")
TIMEOUT_S = _grok("TIMEOUT_S", "Seconds for one xAI call.", "120")
KEEPALIVE_S = _grok("KEEPALIVE_S", "Seconds an idle connection to xAI is kept.", "300")
CONCURRENCY = _grok("CONCURRENCY", "xAI calls in flight at once.", "8")
QUEUE_TIMEOUT_S = _grok("QUEUE_TIMEOUT_S", "Seconds a request waits for a slot.", "30")
TEXT_NORMALIZATION = _grok("TEXT_NORMALIZATION", "1 asks xAI to speak numbers and abbreviations as words.", "0")
STREAM_LATENCY = _grok("STREAM_LATENCY", "xAI's optimize_streaming_latency for streams, 0-2.", "1")
VOICES_TTL_S = _grok("VOICES_TTL_S", "Seconds the built-in voice list is cached.", "3600")
MAX_CLIP_MB = _grok("MAX_CLIP_MB", "Largest /clone-voice upload.", "25")
PUBLIC_URL = _grok("PUBLIC_URL", "Base of the audio_url /synthesise returns.", "http://localhost:8145")
MEDIA_TTL_S = _grok("MEDIA_TTL_S", "Seconds a stored WAV is kept; 0 keeps them.", "86400")
MEDIA_MAX_FILES = _grok("MEDIA_MAX_FILES", "Most WAVs kept, oldest removed first; 0: no limit.", "500")

SETTINGS = (
    API_TOKEN,
    CLONE_TOKENS,
    CLONE_INSECURE,
    REQUIRE_CONSENT,
    SYNTHESIS_INSECURE,
    API_BASE,
    DEFAULT_VOICE,
    MAX_CHARS,
    DAILY_CHARS,
    MAX_AUDIO_S,
    TIMEOUT_S,
    KEEPALIVE_S,
    CONCURRENCY,
    QUEUE_TIMEOUT_S,
    TEXT_NORMALIZATION,
    STREAM_LATENCY,
    VOICES_TTL_S,
    MAX_CLIP_MB,
    PUBLIC_URL,
    MEDIA_TTL_S,
    MEDIA_MAX_FILES,
)
