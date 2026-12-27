"""A bridge given no token of its own sends the engines' caller token, under its ARGUS_ECHO_* name or its old one."""

import os
import subprocess
import sys

import pytest

ENGINE = os.path.join(os.path.dirname(__file__), "..")
BRIDGES = [("tts_bridge", "TTS_TOKEN"), ("asr_bridge", "STT_TOKEN")]


def _token(module, attribute, **env):
    # Each bridge reads its token at import, so each case is a fresh interpreter.
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_TOKEN")}
    code = f"import {module}; print({module}.{attribute})"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ENGINE, env={**clean, **env}, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


@pytest.mark.parametrize(("module", "own"), BRIDGES)
def test_the_caller_token_is_the_fallback_under_either_name(module, own):
    assert _token(module, own) == ""
    assert _token(module, own, ECHO_API_TOKEN="old") == "old"
    assert _token(module, own, ECHO_API_TOKEN="old", ARGUS_ECHO_API_TOKEN="new") == "new"
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="new", **{own: "its-own"}) == "its-own"
