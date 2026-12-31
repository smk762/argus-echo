"""Whether Miso may send /clone-voice reference clips to a speech-to-text engine.

Voice clips are personal data. An empty ``ARGUS_ECHO_MISO_STT_URL`` means they stay on the Miso
host: it does not fall through to the suite-wide ``ARGUS_WHISPER_URL``, which is often
set for the whisper engine or the Wyoming bridge and is not consent to upload them.
"""

from __future__ import annotations

from argus_cortex.peers import peer_url
from argus_cortex.settings import get
from declared import STT_URL

_OFF = "off"
_OLDEST = "MISO_WHISPER_URL"


def stt_opt_in() -> str | None:
    """The Miso variable that names an STT engine, or None when clips must not be sent.

    ``ARGUS_ECHO_MISO_STT_URL`` (or its old name ``MISO_STT_URL``) decides when it is set anywhere, the suite file
    included: ``off`` refuses even if the environment still has the oldest name, ``MISO_WHISPER_URL``. Only when it is
    blank everywhere does that name count, and never ``ARGUS_WHISPER_URL``.
    """
    own = STT_URL.get()
    if own:
        if own.lower() == _OFF:
            return None
        _, sep, var = (STT_URL.source() or "").partition(":")
        return var if sep and var else None
    # nosemgrep: peer-url-fallback -- no suite-wide fallback on purpose: ARGUS_WHISPER_URL is not consent to upload clips
    oldest = get(_OLDEST)
    if oldest and oldest.lower() != _OFF:
        return _OLDEST
    return None


def stt_url() -> str:
    """Absolute http(s) URL to send clips to, or "" when transcription is off.

    A value that is not an absolute http(s) URL raises ``PeerRefused`` (the variable
    is named, never the value), the same as argus-cortex's peer resolver.
    """
    name = stt_opt_in()
    # Only the variable that opted in: given every name, the resolver would order them its own way.
    return (peer_url("whisper", name) or "") if name else ""


def suite_whisper_ignored() -> bool:
    """True when ``ARGUS_WHISPER_URL`` is set and reference clips will not be sent there."""
    if stt_opt_in() is not None:
        return False
    raw = get("ARGUS_WHISPER_URL")
    return bool(raw) and raw.lower() != _OFF
