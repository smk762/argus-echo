"""Synthesis names the engine, model, clone and that this engine rendered the audio locally."""

from urllib.parse import quote

import pytest
import xtts_server as xs
from fastapi.testclient import TestClient
from test_cpu_fallback import _CpuMgr, _StreamModel


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(xs, "_resolve_latents", lambda req, consumer=None: (None, None))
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


def test_empty_clone_id_reports_null_and_non_ascii_checkpoint_model_header_is_quoted(client, monkeypatch):
    r = client.post("/synthesise", json={"text": "hi", "language": "en", "device": "cpu", "voice_clone_id": ""})
    assert r.status_code == 200, r.text
    assert r.json()["clone"] is None

    checkpoint = "forge/café 7"
    monkeypatch.setattr(xs._mgr, "identity", lambda: {"checkpoint": checkpoint, "weights_fingerprint": "fp"})
    stream = client.post("/synthesise/stream", json={"text": "hi", "device": "cpu"})
    assert stream.status_code == 200, stream.text
    assert stream.headers["x-echo-model"] == quote(checkpoint)
    assert stream.headers["x-echo-checkpoint"] == quote(checkpoint)
    assert stream.headers["x-echo-clone"] == ""
