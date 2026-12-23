"""Whether Miso may send /clone-voice reference clips to a speech-to-text engine.

Voice clips are personal data. An empty ``MISO_STT_URL`` means they stay on the Miso
host: it does not fall through to the suite-wide ``ARGUS_WHISPER_URL``, which is often
set for the whisper engine or the Wyoming bridge and is not consent to upload them.
"""

from __future__ import annotations

import os

from argus_cortex.peers import peer_url

_OFF = "off"


def _set(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def stt_opt_in() -> str | None:
    """The Miso variable that names an STT engine, or None when clips must not be sent.

    ``MISO_STT_URL=off`` refuses even if ``MISO_WHISPER_URL`` is set. A blank
    ``MISO_STT_URL`` falls through only to that old name, never to ``ARGUS_WHISPER_URL``.
    """
    own = _set("MISO_STT_URL")
    if own:
        return None if own.lower() == _OFF else "MISO_STT_URL"
    legacy = _set("MISO_WHISPER_URL")
    if legacy and legacy.lower() != _OFF:
        return "MISO_WHISPER_URL"
    return None


def stt_url() -> str:
    """Absolute http(s) URL to send clips to, or "" when transcription is off.

    A value that is not an absolute http(s) URL raises ``PeerRefused`` (the variable
    is named, never the value), the same as argus-cortex's peer resolver.
    """
    if stt_opt_in() is None:
        return ""
    return peer_url("whisper", "MISO_STT_URL", "MISO_WHISPER_URL") or ""


def suite_whisper_ignored() -> bool:
    """True when ``ARGUS_WHISPER_URL`` is set and reference clips will not be sent there."""
    if stt_opt_in() is not None:
        return False
    raw = _set("ARGUS_WHISPER_URL")
    return bool(raw) and raw.lower() != _OFF
