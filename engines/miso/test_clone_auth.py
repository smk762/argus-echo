"""ECHO_CLONE_TOKEN guards the clone routes that create, export, replace or delete a stored voice: once it is set
they need `Authorization: Bearer <token>` (401 otherwise); unset, they answer as before. docs/api.md#security.
GET /media serves generated audio only, never the files of a clone."""

import pytest
from fastapi.testclient import TestClient

import miso_server as srv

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
    local = srv.LocalStorage(str(tmp_path / "data"), "http://x")
    monkeypatch.setattr(srv, "_storage", local)
    return local


@pytest.fixture
def client(storage):
    return TestClient(srv.app)


TOKEN = "clone-s3cret"


def _call(client, route, headers=None):
    method, path = route
    if method == "post":
        # No body: an open route answers 422 from validation, a guarded one 401 before the body is looked at.
        return client.post(path, headers=headers)
    return client.request(method.upper(), path, headers=headers)


def test_clone_routes_need_the_token_once_it_is_set(monkeypatch, client):
    monkeypatch.setenv("ECHO_CLONE_TOKEN", TOKEN)
    for route in ROUTES:
        r = _call(client, route)
        assert r.status_code == 401, route
        assert r.headers.get("www-authenticate") == "Bearer", route
        assert _call(client, route, {"Authorization": "Bearer wrong"}).status_code == 401, route
        assert _call(client, route, {"Authorization": f"Bearer {TOKEN}"}).status_code == OPEN_STATUS[route], route


def test_clone_routes_stay_open_while_the_token_is_unset(monkeypatch, client):
    monkeypatch.setenv("ECHO_CLONE_TOKEN", "")
    for route in ROUTES:
        assert _call(client, route).status_code == OPEN_STATUS[route], route


def test_the_admin_token_does_not_open_the_clone_routes(monkeypatch, client):
    monkeypatch.setenv("ECHO_CLONE_TOKEN", TOKEN)
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-s3cret")
    for route in ROUTES:
        assert _call(client, route, {"Authorization": "Bearer admin-s3cret"}).status_code == 401, route


def test_media_serves_generated_audio_but_never_a_clone(storage, client):
    storage.put("generated/voice/a.wav", b"RIFF")
    for name in ("prompt.pt", "meta.json", "ref.wav"):
        storage.put(f"voice_clones/alice/{name}", b"voice")
    assert client.get("/media/generated/voice/a.wav").content == b"RIFF"
    for key in (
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
