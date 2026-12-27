"""Keep a developer's suite file out of the tests: the server copies it into the environment at import
(argus_cortex.settings.apply), and a failed assert could print a value from it."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
# Caller auth stays open on a loopback bind while ECHO_API_TOKEN is unset, as a developer runs the server.
os.environ["UVICORN_HOST"] = "127.0.0.1"
os.environ["ARGUS_PUBLISHED_BIND"] = "127.0.0.1"
os.environ.pop("ARGUS_ECHO_API_TOKEN", None)  # a developer's shell may export it
