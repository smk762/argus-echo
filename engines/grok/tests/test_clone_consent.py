"""Grok /clone-voice stores a consent record against xAI's voice id; ECHO_REQUIRE_CONSENT=1 refuses without one."""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as gs  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_grok_server import KEY, FakeXai  # noqa: E402


@pytest.fixture
def xai(monkeypatch, tmp_path):
    fake = FakeXai()
    monkeypatch.setattr(gs, "transport", httpx.MockTransport(fake))
    monkeypatch.setattr(gs, "DATA_DIR", tmp_path)
    monkeypatch.setattr(gs, "_voices_cache", (None, []))
    monkeypatch.setattr(gs, "_spent_day", -1, raising=False)
    monkeypatch.setenv("XAI_API_KEY", KEY)
    yield fake
    asyncio.run(gs._close_client())


@pytest.fixture
def client():
    return TestClient(gs.app, raise_server_exceptions=False)


CONSENT = "consent:" + ("ab" * 32)
VOICE = {
    "voice_id": "nlbqfwie",
    "name": "Narrator",
    "language": "en",
    "created_at": "2026-11-29T00:00:00Z",
}


def _clone(client, **data):
    return client.post(
        "/clone-voice",
        data={"companion_id": "narrator", "voice_name": "Narrator", "language": "en", **data},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
    )


def test_default_off_clones_without_a_consent_id(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client)
    assert r.status_code == 201, r.text
    assert r.json()["consent_id"] is None
    assert not (gs.DATA_DIR / "consent.json").exists()


def test_a_consent_id_is_stored_against_xais_voice_id(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client, consent_id=CONSENT)
    assert r.status_code == 201, r.text
    assert r.json()["consent_id"] == CONSENT
    assert json.loads((gs.DATA_DIR / "consent.json").read_text()) == {"nlbqfwie": CONSENT}


def test_require_consent_refuses_before_xai_is_called(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "1")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client)
    assert r.status_code == 422
    assert "consent_id" in r.json()["error"]
    assert xai.seen == []


def test_require_consent_accepts_a_clone_that_names_one(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "true")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client, consent_id=CONSENT)
    assert r.status_code == 201, r.text
    assert json.loads((gs.DATA_DIR / "consent.json").read_text())["nlbqfwie"] == CONSENT


def test_a_malformed_consent_id_is_422_and_xai_is_not_called(xai, client):
    r = _clone(client, consent_id="../etc/passwd")
    assert r.status_code == 422
    assert xai.seen == []


def test_listed_clones_carry_the_stored_consent_id(xai, client):
    (gs.DATA_DIR / "consent.json").write_text(json.dumps({"aaaaaaaa": CONSENT}))
    xai.routes[("GET", "/v1/custom-voices")] = httpx.Response(
        200, json={"voices": [{"voice_id": "aaaaaaaa", "name": "Narrator"}], "pagination_token": None}
    )
    clones = client.get("/clones").json()["clones"]
    assert clones[0]["consent_id"] == CONSENT


def test_delete_clears_the_consent_record(xai, client):
    (gs.DATA_DIR / "consent.json").write_text(json.dumps({"nlbqfwie": CONSENT}))
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(200, json={"deleted": True})
    assert client.delete("/clones/nlbqfwie").status_code == 200
    assert json.loads((gs.DATA_DIR / "consent.json").read_text()) == {}
