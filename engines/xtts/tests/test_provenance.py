"""Synthesis names the engine, model, clone and that this engine rendered the audio locally."""

from urllib.parse import quote

from test_cpu_fallback import _CpuMgr, _StreamModel  # noqa: F401
import xtts_server as xs
from fastapi.testclient import TestClient
import pytest


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(xs, "_resolve_latents", lambda req: (None, None))
    monkeypatch.setattr(xs, "_run_inference", lambda *a: [0.0] * 240)
    monkeypatch.setattr(xs, "_upload_to_s3", lambda data, key: f"http://s3/{key}")
    monkeypatch.setattr(xs, "_mgr", _CpuMgr(_StreamModel()))
    return TestClient(xs.app, raise_server_exceptions=False)


def test_synthesise_names_engine_model_clone_and_local_renderer(client):
    clone = "voice_clones/alice/prompt.pt"
    r = client.post("/synthesise", json={"text": "hi", "language": "en", "device": "cpu", "voice_clone_id": clone})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["engine"], body["clone"], body["renderer"]) == ("xtts-v2", clone, "local")
    assert body["model"]


def test_stream_headers_name_engine_model_clone_and_local_renderer(client):
    clone = "voice_clones/alice/prompt.pt"
    r = client.post("/synthesise/stream", json={"text": "hi", "device": "cpu", "voice_clone_id": clone})
    assert r.status_code == 200, r.text
    assert r.headers["x-echo-engine"] == "xtts-v2"
    assert r.headers["x-echo-clone"] == quote(clone)
    assert r.headers["x-echo-renderer"] == "local"
    assert r.headers["x-echo-model"]
