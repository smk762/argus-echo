"""The settings the bridges read, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. Compose gives each bridge its own values, so these names are the container's:
``.env`` has one per bridge (``ARGUS_ECHO_WYOMING_XTTS_TOKEN`` reaches the XTTS bridge as ``..._TTS_TOKEN``).
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlsplit

from argus_cortex.net import is_loopback_host, plaintext_credential_host
from argus_cortex.settings import Setting, service_env

API_TOKEN = Setting(
    service_env("echo", "API_TOKEN"),
    "Caller bearer for the writes no other token covers. Unset: open on a loopback bind, closed off it.",
    aliases=("ECHO_API_TOKEN",),
    secret=True,
)


def _bridge(name: str, help: str, default: str | None = None, *old: str, secret: bool = False) -> Setting:  # noqa: A002
    return Setting(
        service_env("echo", f"WYOMING_{name}"),
        help,
        default=default,
        aliases=old or (f"WYOMING_{name}",),
        secret=secret,
    )


URI = _bridge("URI", "Where the bridge listens. Unset: 127.0.0.1 only, on 10200 (TTS) or 10300 (ASR).")

TTS_URL = _bridge("TTS_URL", "The TTS engine.", "http://xtts:8031", "TTS_URL", "XTTS_URL")
TTS_TOKEN = _bridge("TTS_TOKEN", "Bearer the TTS bridge sends: a consumer's token.", None, "TTS_TOKEN", secret=True)
TTS_DEFAULT_SPEAKER = _bridge(
    "TTS_DEFAULT_SPEAKER", "Built-in speaker offered, and used by default.", "Claribel Dervla", "XTTS_DEFAULT_SPEAKER"
)
TTS_DEFAULT_VOICE = _bridge("TTS_DEFAULT_VOICE", "Voice for a request that names none.", "")
TTS_LANGUAGE = _bridge("TTS_LANGUAGE", "Language of a request that names none.", "en")
TTS_LANGUAGES = _bridge("TTS_LANGUAGES", "Languages offered, comma-separated. Unset: the engine's own list.", "")
TTS_LIST_SPEAKERS = _bridge("TTS_LIST_SPEAKERS", "1 offers every built-in speaker (this loads XTTS and Qwen).", "0")
TTS_TIMEOUT = _bridge("TTS_TIMEOUT", "Seconds to wait for the engine.", "300")
TTS_PROGRAM_NAME = _bridge("TTS_PROGRAM_NAME", "Name shown in Home Assistant.", "xtts")
TTS_PROGRAM_DESC = _bridge("TTS_PROGRAM_DESC", "Its description.", "XTTS-v2 (zero-shot voice cloning + streaming)")
TTS_ATTRIBUTION_NAME = _bridge("TTS_ATTRIBUTION_NAME", "Whose model it is.", "Coqui XTTS-v2")
TTS_ATTRIBUTION_URL = _bridge("TTS_ATTRIBUTION_URL", "The model's page.", "https://github.com/coqui-ai/TTS")

ASR_URL = _bridge("ASR_URL", "The speech-to-text engine.", "http://whisper:8031", "STT_URL")
ASR_TOKEN = _bridge("ASR_TOKEN", "Bearer the ASR bridge sends.", None, "STT_TOKEN", secret=True)
ASR_LANGUAGE = _bridge("ASR_LANGUAGE", "Language of a request that names none. Unset: detect.", "")
ASR_TIMEOUT = _bridge("ASR_TIMEOUT", "Seconds to wait for a transcript.", "120")
ASR_CONNECT_TIMEOUT = _bridge("ASR_CONNECT_TIMEOUT", "Seconds to wait for a connection.", "5")
ASR_MAX_SECONDS = _bridge("ASR_MAX_SECONDS", "Longest utterance.", "300")
ASR_PROGRAM_NAME = _bridge("ASR_PROGRAM_NAME", "Name shown in Home Assistant.", "whisper")
ASR_PROGRAM_DESC = _bridge(
    "ASR_PROGRAM_DESC", "Its description.", "Whisper large-v3-turbo (faster-whisper) on argus-echo"
)
ASR_MODEL_NAME = _bridge("ASR_MODEL_NAME", "Model name offered.", "large-v3-turbo")
ASR_ATTRIBUTION_NAME = _bridge(
    "ASR_ATTRIBUTION_NAME", "Whose model it is.", "OpenAI Whisper (MIT), via faster-whisper (MIT)"
)
ASR_ATTRIBUTION_URL = _bridge("ASR_ATTRIBUTION_URL", "The model's page.", "https://github.com/SYSTRAN/faster-whisper")

SETTINGS = (
    API_TOKEN,
    URI,
    TTS_URL,
    TTS_TOKEN,
    TTS_DEFAULT_SPEAKER,
    TTS_DEFAULT_VOICE,
    TTS_LANGUAGE,
    TTS_LANGUAGES,
    TTS_LIST_SPEAKERS,
    TTS_TIMEOUT,
    TTS_PROGRAM_NAME,
    TTS_PROGRAM_DESC,
    TTS_ATTRIBUTION_NAME,
    TTS_ATTRIBUTION_URL,
    ASR_URL,
    ASR_TOKEN,
    ASR_LANGUAGE,
    ASR_TIMEOUT,
    ASR_CONNECT_TIMEOUT,
    ASR_MAX_SECONDS,
    ASR_PROGRAM_NAME,
    ASR_PROGRAM_DESC,
    ASR_MODEL_NAME,
    ASR_ATTRIBUTION_NAME,
    ASR_ATTRIBUTION_URL,
)


def from_environment(setting: Setting) -> str | None:
    """*setting*, whose old names (``TTS_URL``, ``STT_TOKEN``, ...) don't say they are a bridge's. They count in the
    environment only, where they always did: in the suite file, which every service reads, one may be meant for another
    program, and would point a bridge elsewhere or hand it a token. The new name counts in both."""
    if (setting.source() or "").startswith("file:") and setting.source() != f"file:{setting.name}":
        return setting.default
    return setting.get()


def bridge_token(own: Setting) -> tuple[str, bool]:
    """``(token, whether it is the bridge's own)``: *own*, else the engines' caller token. Whitespace in *own* is a
    choice to send none, so it doesn't fall back; an empty value (compose passing an unset one) does."""
    own_value = os.environ.get(own.name, "")
    if own_value and not own_value.strip():
        return "", True
    given = next((raw for name in (own.name, *own.aliases) if (raw := os.environ.get(name, "")).strip()), "")
    if token := from_environment(own):
        return (token if token.strip() else given), True
    if given:
        return given, True
    return API_TOKEN.get() or "", False


def serves_only_this_host(uri: str) -> bool:
    """Whether only this host can reach a bridge listening on ``uri``: a Unix socket, stdio, or a loopback address."""
    parts = urlsplit(uri)
    return parts.scheme in ("unix", "stdio") or is_loopback_host(parts.hostname or "")


def bearer_headers(
    token: str,
    url: str,
    *,
    token_var: str,
    logger: logging.Logger,
    already_logged: bool,
) -> tuple[dict[str, str], bool]:
    """``Authorization`` header for *url*, or nothing when *token* is empty or *url* is plain http to an unlisted host
    (argus-cortex's rule). Returns ``(headers, refusal_logged)``."""
    if not token:
        return {}, already_logged
    if host := plaintext_credential_host(url):
        if not already_logged:
            # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure -- names the variable and the host; the token is never an argument
            logger.error(
                "not sending %s to %s over plain http; use https, or add the host to ARGUS_PLAIN_HTTP_KEY_HOSTS",
                token_var,
                host,
            )
        return {}, True
    return {"Authorization": f"Bearer {token}"}, already_logged
