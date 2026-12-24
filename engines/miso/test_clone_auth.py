"""The clone routes that create, export, replace or delete a stored voice take a named consumer's token from
ECHO_CLONE_TOKENS (`consumer:token` pairs): closed (503) while none is configured unless ECHO_CLONE_INSECURE=1, 401
for a missing or unknown token, and the consumer's name (never the token) is logged. docs/api.md#security.
GET /media serves generated audio only, never the files of a clone."""

import pytest
import structlog
from fastapi.testclient import TestClient

import miso_server as SERVER

ROUTES = (
    ("post", "/clone-voice"),
    ("post", "/clones/import"),
    ("get", "/clones/nobody/download"),
    ("delete", "/clones/nobody"),
)
#: What each request gets once it is let through: an empty body fails validation, and the clone doesn't exist.
OPEN_STATUS = {ROUTES[0]: 422, ROUTES[1]: 422, ROUTES[2]: 404, ROUTES[3]: 404}


@pytest.fixture
def storage(monkeypatch, tmp_path):
    local = SERVER.LocalStorage(str(tmp_path / "data"), "http://x")
    monkeypatch.setattr(SERVER, "_storage", local)
    return local


@pytest.fixture
def client(storage):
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


def test_the_insecure_opt_in_stays_closed_off_a_loopback_bind(monkeypatch, client):
    # ECHO_CLONE_INSECURE=1 in a container (listening on every interface) or published past loopback must not open
    # the routes to the network: the same bind rule as argus-cortex's ARGUS_ADMIN_INSECURE.
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")
    for listen, published in (("0.0.0.0", "127.0.0.1"), ("127.0.0.1", "0.0.0.0"), ("127.0.0.1", ""), ("", "")):
        monkeypatch.setenv("UVICORN_HOST", listen) if listen else monkeypatch.delenv("UVICORN_HOST", raising=False)
        monkeypatch.setenv("ARGUS_PUBLISHED_BIND", published)
        for route in ROUTES:
            assert _call(client, route).status_code == 503, (listen, published, route)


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


def test_media_serves_generated_audio_but_never_a_clone(storage, client):
    storage.put("generated/voice/a.wav", b"RIFF")
    for name in ("prompt.safetensors", "prompt.pt", "meta.json", "ref.wav"):
        storage.put(f"voice_clones/alice/{name}", b"voice")
    assert client.get("/media/generated/voice/a.wav").content == b"RIFF"
    for key in (
        "voice_clones/alice/prompt.safetensors",
        "voice_clones/alice/prompt.pt",
        "voice_clones/alice/meta.json",
        "voice_clones/alice/ref.wav",
        "generated/..%2Fvoice_clones/alice/meta.json",
        "generated/.%2F..%2Fvoice_clones%2Falice%2Fmeta.json",
        "generated",
        "generated/",
    ):
        r = client.get(f"/media/{key}")
        assert r.status_code == 404, key
        assert b"voice" not in r.content, key
