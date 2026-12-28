"""The access settings the bridges read, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. The bridges' other
variables are still read by name in each bridge.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from argus_cortex.net import is_loopback_host
from argus_cortex.settings import Setting, service_env

API_TOKEN = Setting(
    service_env("echo", "API_TOKEN"),
    "Caller bearer for the writes no other token covers. Unset: open on a loopback bind, closed off it.",
    aliases=("ECHO_API_TOKEN",),
    secret=True,
)

SETTINGS = (API_TOKEN,)


def serves_only_this_host(uri: str) -> bool:
    """Whether only this host can reach a bridge listening on ``uri``: a Unix socket, stdio, or a loopback address."""
    parts = urlsplit(uri)
    return parts.scheme in ("unix", "stdio") or is_loopback_host(parts.hostname or "")
