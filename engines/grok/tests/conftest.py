"""Keep a developer's suite file out of the tests: the server copies it into the environment at import
(argus_cortex.settings.apply), and a failed assert could print a value from it."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
# The clone routes are closed until ECHO_CLONE_TOKENS names a consumer. Tests that exercise what a clone route does
# run with the development opt-in; test_clone_auth.py sets the tokens itself and checks the closed behaviour.
os.environ["ECHO_CLONE_INSECURE"] = "1"
# Synthesis has its own opt-in (ECHO_CLONE_INSECURE never opens it); the synthesis tests run with it too.
os.environ["GROK_SYNTHESIS_INSECURE"] = "1"
# The opt-in counts only on a loopback bind (listen and published), as a developer runs the server.
os.environ["UVICORN_HOST"] = "127.0.0.1"
os.environ["ARGUS_PUBLISHED_BIND"] = "127.0.0.1"
for _name in (
    "API_TOKEN",
    "CLONE_TOKENS",
    "CLONE_INSECURE",
    "REQUIRE_CONSENT",
    "GROK_SYNTHESIS_INSECURE",
):  # a developer's shell may export them
    os.environ.pop(f"ARGUS_ECHO_{_name}", None)
os.environ.pop("ECHO_CLONE_TOKENS", None)
