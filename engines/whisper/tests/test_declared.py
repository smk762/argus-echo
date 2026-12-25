"""Each access setting holds under its ARGUS_ECHO_* name and its old one, from the environment or the suite file."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import declared  # noqa: E402
import stt_server as SERVER  # noqa: E402


@pytest.fixture(autouse=True)
def _nothing_set(monkeypatch):
    for setting in declared.SETTINGS:
        for name in (setting.name, *setting.aliases):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")


def _suite_file(monkeypatch, tmp_path, text):
    path = tmp_path / "suite.env"
    path.write_text(text)
    path.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(path))


@pytest.mark.parametrize("name", ["ARGUS_ECHO_API_TOKEN", "ECHO_API_TOKEN"])
def test_the_caller_token_is_required_under_either_name(monkeypatch, tmp_path, name):
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    assert not SERVER._caller_token_required()
    monkeypatch.setenv(name, "caller-token-0123456789abcdef")
    assert SERVER._caller_token_required() and SERVER._caller_token() == "caller-token-0123456789abcdef"
    monkeypatch.setenv(name, "")  # blank is unset, so the suite file's value counts
    _suite_file(monkeypatch, tmp_path, f"{name}=file-token-0123456789abcdef\n")
    assert SERVER._caller_token() == "file-token-0123456789abcdef"
