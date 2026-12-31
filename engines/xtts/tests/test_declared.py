"""Each access setting holds under its ARGUS_ECHO_* name and its old one, from the environment or the suite file."""

import asyncio

import declared
import pytest
import xtts_server as SERVER
from starlette.exceptions import HTTPException  # noqa: E402
from starlette.requests import HTTPConnection  # noqa: E402

CONSENT_REQUIRED = "a consent_id is required while ARGUS_ECHO_REQUIRE_CONSENT is set"


def _refusal(dependency) -> int | None:
    """The status the route guard *dependency* answers a write that carries no token, or None when it lets it in."""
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
        return exc.status_code
    return None


def _refuses(dependency) -> bool:
    """Whether *dependency* turns that write away. argus-cortex's guards do it two ways: 401 when a token is configured
    and the caller sent none, 503 when none is configured and the route is therefore closed. They never answer 403."""
    return _refusal(dependency) in (401, 503)


def test_refuses_counts_a_missing_token_and_a_closed_route_only():
    async def _fail(status: int):
        raise HTTPException(status_code=status, detail="boom")

    for status in (401, 503):
        assert _refuses(lambda _conn, status=status: _fail(status)), status
    for status in (403, 404, 500):
        assert not _refuses(lambda _conn, status=status: _fail(status)), status


@pytest.mark.parametrize(
    ("guard", "variable", "value"),
    [
        ("_require_caller", "ARGUS_ECHO_API_TOKEN", "caller-token-0123456789abcdef"),
        ("_clone_consumer", "ARGUS_ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef"),
    ],
)
def test_a_guard_answers_503_with_no_token_configured_and_401_with_one(monkeypatch, guard, variable, value):
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")  # off loopback, so an unset token closes the route
    assert _refusal(getattr(SERVER, guard)) == 503
    monkeypatch.setenv(variable, value)
    assert _refusal(getattr(SERVER, guard)) == 401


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
