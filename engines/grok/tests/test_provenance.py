"""Synthesis names the engine, model, clone and that xAI rendered the audio."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as gs  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_grok_server import KEY, FakeXai, _tts_ok  # noqa: E402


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


def test_synthesise_names_engine_model_clone_and_xai(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    r = client.post("/synthesise", json={"text": "hello", "voice_clone_id": "nlbqfwie"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["engine"], body["model"], body["clone"], body["renderer"]) == (
        "grok",
        "nlbqfwie",
        "nlbqfwie",
        "xai",
    )


def test_stream_headers_name_engine_model_clone_and_xai(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    r = client.post("/synthesise/stream", json={"text": "hello", "speaker": "ara"})
    assert r.status_code == 200, r.text
    assert r.headers["x-echo-engine"] == "grok"
    assert r.headers["x-echo-model"] == "ara"
    assert r.headers["x-echo-clone"] == ""
    assert r.headers["x-echo-renderer"] == "xai"


def test_stream_clone_header_names_the_clone(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    r = client.post("/synthesise/stream", json={"text": "hello", "voice_clone_id": "nlbqfwie"})
    assert r.status_code == 200, r.text
    assert r.headers["x-echo-clone"] == "nlbqfwie"
    assert r.headers["x-echo-renderer"] == "xai"


def test_synthesise_empty_clone_id_reports_null(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    r = client.post("/synthesise", json={"text": "hello", "speaker": "ara", "voice_clone_id": ""})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["clone"] is None
    assert body["model"] == "ara"
