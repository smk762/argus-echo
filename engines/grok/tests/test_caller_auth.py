"""Grok's synthesis and clone routes already take ECHO_CLONE_TOKENS, so the optional caller bearer does not
replace that check. GET /health stays open. docs/api.md#security."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as SERVER  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TOKEN = "caller-token-0123456789abcdef"
CONSUMER = "mask-token-0123456789abcdef"


@pytest.fixture
def client():
    return TestClient(SERVER.app)


def test_health_stays_open_off_loopback_without_a_caller_token(monkeypatch, client):
    monkeypatch.delenv("ECHO_API_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")
    assert client.get("/health").status_code == 200


def test_synthesis_still_takes_the_consumer_token_when_a_caller_token_is_set(monkeypatch, client):
    monkeypatch.setenv("ECHO_API_TOKEN", TOKEN)
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{CONSUMER}")
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "0.0.0.0")
    assert client.post("/synthesise").status_code == 401
    assert client.post("/synthesise", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401
    assert client.post("/synthesise", headers={"Authorization": f"Bearer {CONSUMER}"}).status_code == 422
