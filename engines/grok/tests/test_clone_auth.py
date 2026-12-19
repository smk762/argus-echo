"""Synthesis (xAI bills every utterance) and the clone routes that create or delete a stored voice take a named consumer's token from
ECHO_CLONE_TOKENS (`consumer:token` pairs): closed (503) while none is configured unless ECHO_CLONE_INSECURE=1, 401
for a missing or unknown token, and the consumer's name (never the token) is logged. docs/api.md#security."""

import os
import sys

import pytest
import structlog

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as SERVER  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

#: Grok keeps no clone archive, so it has no download or import route. xAI keeps the voice; the engine records its
#: owner in GROK_DATA_DIR/owners.json (test_grok_server.py checks the 404 to another consumer).
ROUTES = (
    ("post", "/synthesise"),
    ("post", "/synthesise/stream"),
    ("post", "/clone-voice"),
    ("delete", "/clones/bad.id"),
)
OPEN_STATUS = dict.fromkeys(ROUTES, 422)


@pytest.fixture
def client():
    return TestClient(SERVER.app)


MASK = "mask-token-0123456789abcdef"
COMPOSER = "composer-token-0123456789abcdef"
TOKENS = f"argus-mask:{MASK}, agent-composer:{COMPOSER}"


def _call(client, route, headers=None):
    method, path = route
    if method == "post":
        # No body: an open route answers 422 from validation, a guarded one 401 or 503 before the body is looked at.
        return client.post(path, headers=headers)
    return client.request(method.upper(), path, headers=headers)


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_clone_routes_are_closed_while_no_consumer_token_is_configured(monkeypatch, client):
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    for insecure in ("", "0", "no"):
        monkeypatch.setenv("ECHO_CLONE_INSECURE", insecure)
        for route in ROUTES:
            assert _call(client, route).status_code == 503, (insecure, route)
            assert _call(client, route, _bearer(MASK)).status_code == 503, (insecure, route)


def test_the_insecure_opt_in_opens_them_while_no_token_is_configured(monkeypatch, client):
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")
    for route in ROUTES:
        assert _call(client, route).status_code == OPEN_STATUS[route], route


def test_the_insecure_opt_in_counts_only_on_a_loopback_bind(monkeypatch, client):
    # ECHO_CLONE_INSECURE used to open the routes on any bind, a container on 0.0.0.0 included. Like the suite's
    # ARGUS_ADMIN_INSECURE, it now needs the server listening on loopback and published on loopback.
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")
    for listen, published in (("0.0.0.0", "127.0.0.1"), ("127.0.0.1", ""), ("127.0.0.1", "0.0.0.0"), ("", "")):
        monkeypatch.setenv("UVICORN_HOST", listen)
        monkeypatch.setenv("ARGUS_PUBLISHED_BIND", published)
        for route in ROUTES:
            assert _call(client, route).status_code == 503, (listen, published, route)
    monkeypatch.delenv("UVICORN_HOST")  # unset listens on every interface, as the image does
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    for route in ROUTES:
        assert _call(client, route).status_code == 503, route


def test_each_named_consumer_gets_in_and_nobody_else(monkeypatch, client):
    monkeypatch.setenv("ECHO_CLONE_TOKENS", TOKENS)
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")  # a configured token wins over the opt-in
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-token-0123456789abcdef")
    for route in ROUTES:
        r = _call(client, route)
        assert r.status_code == 401, route
        assert r.headers.get("www-authenticate") == "Bearer", route
        for wrong in ("wrong-token-0123456789abcdef", "admin-token-0123456789abcdef", "argus-mask"):
            assert _call(client, route, _bearer(wrong)).status_code == 401, (route, wrong)
        for token in (MASK, COMPOSER):
            assert _call(client, route, _bearer(token)).status_code == OPEN_STATUS[route], route


def test_the_consumer_is_logged_and_the_token_never_is(monkeypatch, client):
    monkeypatch.setenv("ECHO_CLONE_TOKENS", TOKENS)
    with structlog.testing.capture_logs() as logs:
        _call(client, ROUTES[-1], _bearer(COMPOSER))
        _call(client, ROUTES[-1], _bearer("wrong-token-0123456789abcdef"))
    calls = [e for e in logs if e["event"] == "clone_route_call"]
    assert [e["consumer"] for e in calls] == ["agent-composer"]
    assert any(e["event"] == "clone_route_refused" for e in logs)
    assert COMPOSER not in repr(logs) and "wrong-token" not in repr(logs)


def test_malformed_and_duplicate_entries_are_skipped_without_echoing_them(monkeypatch, client):
    monkeypatch.setattr(SERVER, "_clone_tokens_warned", set())
    monkeypatch.setenv(
        "ECHO_CLONE_TOKENS",
        f"Upper:{MASK}x nocolon short:abc argus-mask:{MASK} copycat:{MASK}",
    )
    with structlog.testing.capture_logs() as logs:
        assert _call(client, ROUTES[-1], _bearer(MASK)).status_code == OPEN_STATUS[ROUTES[-1]]
        assert _call(client, ROUTES[-1], _bearer(MASK + "x")).status_code == 401
    assert [e["consumer"] for e in logs if e["event"] == "clone_route_call"] == ["argus-mask"]
    skipped = sorted(e["entry"] for e in logs if e["event"] == "clone_token_entry_skipped")
    assert skipped == [1, 2, 3, 5]
    assert MASK not in repr(logs)
