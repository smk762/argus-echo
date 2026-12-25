"""GET /health is argus-cortex's ServiceHealth and ResidentHealth (what argus-iris reads) in one body, names the echo
capabilities served, and keeps every field it had before ServiceHealth. The loading 503 is Qwen's own body.

Torch is stubbed by test_tts_server's pattern; no model loads.
"""

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import tts_server  # noqa: E402
from argus_cortex.gpu_wire import ResidentHealth  # noqa: E402
from argus_cortex.service import ServiceHealth  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

# What /health returned before it was a ServiceHealth: clients (argus-iris, argus-proof, `argus-echo check`) read these.
FIELDS_BEFORE_SERVICE_HEALTH = {
    "status", "engine", "capabilities", "model", "model_size", "device", "load_models", "default_speaker",
    "model_state", "busy", "idle_s", "keep_alive_gpu", "keep_alive_cpu", "gpu", "weights", "image",
}  # fmt: skip


class HealthTest(unittest.TestCase):
    def test_health_is_resident_health_and_advertises_tts(self):
        r = TestClient(tts_server.app).get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        ResidentHealth.model_validate(body)
        self.assertEqual(body["capabilities"], ["tts"])
        self.assertEqual(body["engine"], "qwen-tts")  # clients key on it (docs/api.md)

    def test_health_lists_the_languages_and_the_fields_qwen_honours(self):
        with mock.patch.object(tts_server, "MODEL_SIZE", "1.7b"):
            body = TestClient(tts_server.app).get("/health").json()
        self.assertEqual(body["languages"], ["de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"])
        for code in body["languages"]:  # every listed language is accepted by the request's normaliser
            self.assertIn(tts_server.ISO_TO_LANGUAGE.get(code, code), tts_server.ISO_TO_LANGUAGE.values(), code)
        self.assertEqual(set(body["honoured_fields"]), set(tts_server.HONOURED_FIELDS))
        self.assertLessEqual(set(body["honoured_fields"]), set(tts_server.SynthesiseRequest.model_fields))

    def test_the_06b_model_does_not_claim_the_instruction_fields(self):
        with mock.patch.object(tts_server, "MODEL_SIZE", "0.6b"):
            fields = TestClient(tts_server.app).get("/health").json()["honoured_fields"]
        self.assertEqual(set(fields), {"voice_clone_id", "speaker", "language", "speed", "seed"})
        # A loaded model's own size wins over TTS_MODEL_SIZE, as for the 422 it drives.
        custom = types.SimpleNamespace(model=types.SimpleNamespace(tts_model_size="1b7"))
        with (
            mock.patch.object(tts_server, "MODEL_SIZE", "0.6b"),
            mock.patch.object(tts_server._mgr, "_custom_model", custom),
        ):
            fields = TestClient(tts_server.app).get("/health").json()["honoured_fields"]
        self.assertIn("voice_description", fields)

    def test_health_is_service_health_and_keeps_every_earlier_field(self):
        body = TestClient(tts_server.app).get("/health").json()
        health = ServiceHealth.model_validate(body)
        self.assertEqual((health.service, health.status, health.capability_names), ("argus-echo", "ok", ("tts",)))
        self.assertIs(body["checks"]["model"]["ok"], True)
        self.assertLessEqual(FIELDS_BEFORE_SERVICE_HEALTH, set(body))
        self.assertEqual(body["model_state"], "unloaded")  # ResidentHealth's fields stay top-level
        self.assertIs(body["busy"], False)

    def test_loading_is_still_503_with_the_body_it_always_had(self):
        with mock.patch.object(tts_server._mgr, "_state", tts_server.ModelState.LOADING):
            r = TestClient(tts_server.app).get("/health")
        self.assertEqual((r.status_code, r.json()), (503, {"status": "loading"}))

    def test_a_failed_load_is_degraded_and_still_200(self):
        with mock.patch.object(tts_server._mgr, "_state", tts_server.ModelState.ERROR):
            r = TestClient(tts_server.app).get("/health")
        self.assertEqual(r.status_code, 200)  # argus-iris raises on anything else
        body = r.json()
        self.assertEqual((body["status"], body["model_state"]), ("degraded", "error"))
        self.assertIs(body["checks"]["model"]["ok"], False)


if __name__ == "__main__":
    unittest.main()
