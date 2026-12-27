"""`speed` on XTTS: passed to inference as the speaking rate, within the contract's 0.7 to 1.5 (clamped), and 1.0
when unset, non-positive or non-finite."""

import numpy as np
import pytest
import xtts_server as xs
from fastapi.testclient import TestClient
from test_cpu_fallback import _CpuMgr, _StreamModel, cuda_calls  # noqa: F401 (cuda_calls is a fixture)

CASES = [(None, 1.0), (0, 1.0), (-1, 1.0), (1.0, 1.0), (0.7, 0.7), (1.2, 1.2), (1.5, 1.5), (0.2, 0.7), (3.0, 1.5)]


def test_effective_speed():
    assert (xs.SPEED_MIN, xs.SPEED_MAX) == (0.7, 1.5)
    for value, want in CASES + [(float("nan"), 1.0), (float("inf"), 1.0)]:
        assert xs._effective_speed(value) == want, value


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(xs, "_gpu_fault", None, raising=False)
    monkeypatch.setattr(xs, "_gpu_memory_info", lambda: None)
    monkeypatch.setattr(xs, "_resolve_latents", lambda req, consumer=None: (None, None))
    return TestClient(xs.app, raise_server_exceptions=False)


@pytest.mark.parametrize("speed,want", CASES)
def test_synthesise_passes_the_clamped_speed(client, monkeypatch, speed, want):
    seen = []
    monkeypatch.setattr(xs, "_mgr", _CpuMgr())
    monkeypatch.setattr(xs, "_run_inference", lambda text, lang, gpt, spk, sp, seed: seen.append(sp) or [0.0] * 240)
    monkeypatch.setattr(xs, "_upload_to_s3", lambda data, key: f"http://s3/{key}")
    r = client.post("/synthesise", json={"text": "hi", "speed": speed})
    assert r.status_code == 200, r.text
    assert seen == [want]


class _RecordingStreamModel(_StreamModel):
    def __init__(self):
        self.speeds = []

    def inference_stream(self, *args, **kwargs):
        self.speeds.append(kwargs["speed"])
        yield np.zeros(4, dtype=np.float32)


@pytest.mark.parametrize("speed,want", CASES)
def test_stream_passes_the_clamped_speed(client, monkeypatch, cuda_calls, speed, want):  # noqa: F811
    model = _RecordingStreamModel()
    monkeypatch.setattr(xs, "_mgr", _CpuMgr(model))
    r = client.post("/synthesise/stream", json={"text": "hi", "speed": speed})
    assert r.status_code == 200, r.text
    assert model.speeds == [want]
