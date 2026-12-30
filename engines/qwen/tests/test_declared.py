"""Each access setting holds under its ARGUS_ECHO_* name and its old one, from the environment or the suite file."""

import asyncio
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

if "torch" not in sys.modules:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import declared  # noqa: E402
import tts_server as SERVER  # noqa: E402
from starlette.exceptions import HTTPException  # noqa: E402
from starlette.requests import HTTPConnection  # noqa: E402

CONSENT_REQUIRED = "a consent_id is required while ARGUS_ECHO_REQUIRE_CONSENT is set"


def _refuses(dependency) -> bool:
    """Whether the route guard *dependency* turns away a write that carries no token (401 or 503)."""
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/x",
        "raw_path": b"/x",
        "query_string": b"",
        "headers": [],
        "server": ("127.0.0.1", 8031),
    }
    try:
        asyncio.run(dependency(HTTPConnection(scope)))
    except HTTPException as exc:
        return exc.status_code in (401, 503)
    return False


def test_refuses_only_counts_auth_status_codes():
    async def _fail(status: int):
        raise HTTPException(status_code=status, detail="boom")

    assert _refuses(lambda _conn: _fail(401))
    assert _refuses(lambda _conn: _fail(503))
    assert not _refuses(lambda _conn: _fail(404))
    assert not _refuses(lambda _conn: _fail(500))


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
    assert not _refuses(SERVER._require_caller)
    monkeypatch.setenv(name, "caller-token-0123456789abcdef")
    assert _refuses(SERVER._require_caller) and SERVER.API_TOKEN.get() == "caller-token-0123456789abcdef"
    monkeypatch.setenv(name, "")  # blank is unset, so the suite file's value counts
    _suite_file(monkeypatch, tmp_path, f"{name}=file-token-0123456789abcdef\n")
    assert SERVER.API_TOKEN.get() == "file-token-0123456789abcdef"


@pytest.mark.parametrize("name", ["ARGUS_ECHO_REQUIRE_CONSENT", "ECHO_REQUIRE_CONSENT"])
def test_consent_is_required_under_either_name(monkeypatch, tmp_path, name):
    assert SERVER._consent_from_form("") == (None, None)
    for value in ("1", "true", "YES", " yes "):
        monkeypatch.setenv(name, value)
        assert SERVER._consent_from_form("") == (None, CONSENT_REQUIRED), value
    monkeypatch.setenv(name, "")
    _suite_file(monkeypatch, tmp_path, f"{name}=1\n")
    assert SERVER._consent_from_form("") == (None, CONSENT_REQUIRED)


def test_the_new_name_wins_over_the_old_one(monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "0")
    monkeypatch.setenv("ARGUS_ECHO_REQUIRE_CONSENT", "1")
    assert SERVER._require_consent()
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")
    monkeypatch.setenv("ARGUS_ECHO_CLONE_INSECURE", "0")
    assert _refuses(SERVER._clone_consumer)


@pytest.mark.parametrize("name", ["ARGUS_ECHO_CLONE_TOKENS", "ECHO_CLONE_TOKENS"])
def test_clone_tokens_are_read_under_either_name(monkeypatch, name):
    assert SERVER._CONSUMERS.pairs() == []
    monkeypatch.setenv(name, "argus-mask:mask-token-0123456789abcdef")
    assert SERVER._CONSUMERS.pairs() == [("argus-mask", "mask-token-0123456789abcdef")]


@pytest.mark.parametrize("name", ["ARGUS_ECHO_CLONE_INSECURE", "ECHO_CLONE_INSECURE"])
def test_the_clone_opt_out_needs_a_loopback_bind_under_either_name(monkeypatch, name):
    monkeypatch.setenv("UVICORN_HOST", "127.0.0.1")
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    assert _refuses(SERVER._clone_consumer)
    monkeypatch.setenv(name, "on")  # only 1, true or yes
    assert _refuses(SERVER._clone_consumer)
    monkeypatch.setenv(name, "1")
    assert not _refuses(SERVER._clone_consumer)
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    assert _refuses(SERVER._clone_consumer)
