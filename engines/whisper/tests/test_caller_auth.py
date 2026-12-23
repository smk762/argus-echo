"""Optional caller bearer ECHO_API_TOKEN: open on a loopback bind while unset, required when the bind is not
loopback, and required on loopback too once the token is set. Admin routes keep their own token.
docs/api.md#security."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import stt_server as SERVER  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TOKEN = "caller-token-0123456789abcdef"


@pytest.fixture
def client():
    return TestClient(SERVER.app)


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_transcribe_stays_open_on_loopback_while_the_caller_token_is_unset(monkeypatch, client):
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    assert client.get("/health").status_code in (200, 503)
    assert client.post("/transcribe").status_code == 422
    assert client.post("/transcriptions").status_code in (400, 422)


def test_transcribe_is_closed_off_loopback_while_the_caller_token_is_unset(monkeypatch, client):
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")
    assert client.get("/health").status_code in (200, 503)
    r = client.post("/transcribe")
    assert r.status_code == 503
    assert "ECHO_API_TOKEN" in r.json()["detail"]
    assert client.post("/transcriptions").status_code == 503


def test_a_set_caller_token_is_required_on_loopback_too(monkeypatch, client):
    monkeypatch.setenv("ECHO_API_TOKEN", TOKEN)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
    r = client.post("/transcribe")
    assert r.status_code == 401
    assert r.headers.get("www-authenticate") == "Bearer"
    assert client.post("/transcribe", headers=_bearer("wrong-token-0123456789abcdef")).status_code == 401
    assert client.post("/transcribe", headers=_bearer(TOKEN)).status_code == 422
