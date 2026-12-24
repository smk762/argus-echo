"""/clone-voice stores a consent record id in meta.json; ECHO_REQUIRE_CONSENT=1 refuses a clone without one."""

import json
import sys
import types

import pytest
import xtts_server as xs
from fastapi.testclient import TestClient

CONSENT = "consent:" + ("ab" * 32)


class _Mgr:
    state = xs.ModelState.GPU
    weights = {"checkpoint": None, "files": None}
    active = 0
    _last_used = 0.0

    def identity(self):
        return {"checkpoint": None, "weights_fingerprint": None}

    def lease(self, device=None):
        raise AssertionError("request reached the model")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(xs, "_mgr", _Mgr())
    monkeypatch.setattr(xs, "_owned_by_another", lambda companion_id, consumer: False)
    return TestClient(xs.app, raise_server_exceptions=False)


def test_require_consent_refuses_before_the_model(client, monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "1")
    r = client.post(
        "/clone-voice",
        files=[("audio", ("a.wav", b"x" * 10, "audio/wav"))],
        data={"companion_id": "abc"},
    )
    assert r.status_code == 422
    assert "consent_id" in r.json()["error"]


def test_a_malformed_consent_id_is_422_before_the_model(client):
    r = client.post(
        "/clone-voice",
        files=[("audio", ("a.wav", b"x" * 10, "audio/wav"))],
        data={"companion_id": "abc", "consent_id": "../etc/passwd"},
    )
    assert r.status_code == 422
    assert "consent_id" in r.json()["error"]


def _clone(client, monkeypatch, tmp_path, **data):
    stored = {}

    def preprocess(raw_path):
        out = tmp_path / "proc.wav"
        out.write_bytes(b"")
        return str(out), {"applied": [], "warnings": [], "kept_seconds": 4.0}

    class _Tensor:
        def detach(self):
            return self

        cpu = detach

    class _Lease:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *exc):
            return False

    torch = types.ModuleType("torch")
    torch.save = lambda obj, buf: buf.write(b"STORED")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(xs, "PREPROCESS", True)
    monkeypatch.setattr(xs, "_preprocess_clip", preprocess)
    monkeypatch.setattr(xs, "_audio_duration", lambda path: None)
    monkeypatch.setattr(xs, "_conditioning_latents", lambda paths: (_Tensor(), _Tensor()))
    monkeypatch.setattr(xs._mgr, "lease", lambda *a, **k: _Lease())
    monkeypatch.setattr(xs, "_upload_to_s3", lambda payload, key, ct="": stored.__setitem__(key, payload))
    monkeypatch.setattr(xs, "_read_s3_bytes", lambda key: None)
    monkeypatch.setattr(xs, "_clone_cache", xs.OrderedDict())
    r = client.post(
        "/clone-voice",
        files=[("audio", ("a.wav", b"x" * 10, "audio/wav"))],
        data={"companion_id": "abc", **data},
    )
    return r, stored


def test_default_off_clones_without_a_consent_id(client, monkeypatch, tmp_path):
    r, stored = _clone(client, monkeypatch, tmp_path)
    assert r.status_code == 200, r.text
    assert json.loads(stored["voice_clones/abc/meta.json"])["consent_id"] is None


def test_a_consent_id_is_stored_in_meta_json(client, monkeypatch, tmp_path):
    r, stored = _clone(client, monkeypatch, tmp_path, consent_id=CONSENT)
    assert r.status_code == 200, r.text
    assert r.json()["consent_id"] == CONSENT
    assert json.loads(stored["voice_clones/abc/meta.json"])["consent_id"] == CONSENT


def test_require_consent_accepts_a_clone_that_names_one(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "1")
    r, stored = _clone(client, monkeypatch, tmp_path, consent_id=CONSENT)
    assert r.status_code == 200, r.text
    assert json.loads(stored["voice_clones/abc/meta.json"])["consent_id"] == CONSENT
