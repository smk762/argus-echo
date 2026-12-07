"""ECHO_CLONE_TOKEN guards the clone routes that create, export, replace or delete a stored voice: once it is set
they need `Authorization: Bearer <token>` (401 otherwise); unset, they answer as before. docs/api.md#security."""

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

from fastapi.testclient import TestClient  # noqa: E402

import tts_server  # noqa: E402

ROUTES = (
    ("post", "/clone-voice"),
    ("post", "/clones/import"),
    ("get", "/clones/bad.id/download"),
    ("delete", "/clones/bad.id"),
)
#: What each request gets once it is let through: the body or the id fails validation, so nothing is read or stored.
OPEN_STATUS = dict.fromkeys(ROUTES, 422)


@pytest.fixture
def client():
    return TestClient(tts_server.app)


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
