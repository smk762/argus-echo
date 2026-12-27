"""Keep a developer's suite file out of the tests: miso_server.py copies it into the environment at import
(argus_cortex.settings.apply), and a failed assert could print a value from it."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
# The clone routes are closed until ECHO_CLONE_TOKENS names a consumer. Tests that exercise what a clone route does
# run with the development opt-in; test_clone_auth.py sets the tokens itself and checks the closed behaviour.
os.environ["ECHO_CLONE_INSECURE"] = "1"
# The opt-in counts only on a loopback bind (listen and published), as a developer runs the server.
os.environ["UVICORN_HOST"] = "127.0.0.1"
os.environ["ARGUS_PUBLISHED_BIND"] = "127.0.0.1"
for _name in ("API_TOKEN", "CLONE_TOKENS", "CLONE_INSECURE", "REQUIRE_CONSENT"):  # a developer's shell may export them
    os.environ.pop(f"ARGUS_ECHO_{_name}", None)
os.environ.pop("ECHO_CLONE_TOKENS", None)

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a green
# one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts (thousands of
# examples per test) when a parser of uploaded bytes changes.
from hypothesis import settings as _hyp  # noqa: E402

_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))
