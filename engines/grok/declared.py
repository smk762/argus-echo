"""The access settings this engine reads, declared once (cortex ADR-0010).

``ARGUS_ECHO_<NAME>`` is the name; the one it had before is still read, with a deprecation warning. Each value comes
from the process environment, else the Argus suite file, on every read. Engines don't share code, so each has its own
copy: tests/test_settings.py checks the copies agree with each other and with ``argus_echo.settings``, which
``.env.example`` is generated from. The engine's other variables
are still read by name in its server.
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

SETTINGS = (API_TOKEN, CLONE_TOKENS, CLONE_INSECURE, REQUIRE_CONSENT, SYNTHESIS_INSECURE)
