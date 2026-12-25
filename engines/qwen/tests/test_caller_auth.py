"""Optional caller bearer ECHO_API_TOKEN: open on a loopback bind while unset, required when the bind is not
loopback, and required on loopback too once the token is set. Clone and admin routes keep their own tokens.
docs/api.md#security."""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import tts_server as SERVER  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TOKEN = "caller-token-0123456789abcdef"


@pytest.fixture
def client():
    return TestClient(SERVER.app)


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_synthesis_stays_open_on_loopback_while_the_caller_token_is_unset(monkeypatch, client):
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    assert client.get("/health").status_code == 200
    assert client.post("/synthesise").status_code == 422
    assert client.post("/analyze-clips").status_code == 422


def test_synthesis_is_closed_off_loopback_while_the_caller_token_is_unset(monkeypatch, client):
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")
    assert client.get("/health").status_code == 200
    r = client.post("/synthesise")
    assert r.status_code == 503
    assert "ECHO_API_TOKEN" in r.json()["detail"]
    assert client.post("/analyze-clips").status_code == 503


def test_a_set_caller_token_is_required_on_loopback_too(monkeypatch, client):
    monkeypatch.setenv("ECHO_API_TOKEN", TOKEN)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    r = client.post("/synthesise")
    assert r.status_code == 401
    assert r.headers.get("www-authenticate") == "Bearer"
    assert client.post("/synthesise", headers=_bearer("wrong-token-0123456789abcdef")).status_code == 401
    assert client.post("/synthesise", headers=_bearer(TOKEN)).status_code == 422
    assert client.get("/health").status_code == 200


def test_a_consumer_token_also_passes_the_caller_gate(monkeypatch, client):
    consumer_token = "mask-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{consumer_token}")
    monkeypatch.setenv("ECHO_API_TOKEN", TOKEN)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")
    assert client.post("/synthesise").status_code == 401
    assert client.post("/synthesise", headers=_bearer(consumer_token)).status_code == 422
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    assert client.post("/synthesise").status_code == 401
    assert client.post("/synthesise", headers=_bearer(consumer_token)).status_code == 422
