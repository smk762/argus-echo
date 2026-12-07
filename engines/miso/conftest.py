"""Keep a developer's suite file out of the tests: miso_server.py copies it into the environment at import
(argus_cortex.settings.apply), and a failed assert could print a value from it."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
# The clone routes are closed until ECHO_CLONE_TOKENS names a consumer. Tests that exercise what a clone route does
# run with the development opt-in; test_clone_auth.py sets the tokens itself and checks the closed behaviour.
os.environ["ECHO_CLONE_INSECURE"] = "1"
os.environ.pop("ECHO_CLONE_TOKENS", None)
