"""Synthesis names the engine, clone and that this engine rendered the audio locally. ``model`` stays the slot."""

import os
import sys
from unittest import mock
from urllib.parse import quote

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tts_server  # noqa: E402
from test_checkpoints import CheckpointTestCase  # noqa: E402


class ProvenanceTests(CheckpointTestCase):
    def test_synthesise_names_engine_clone_and_local_renderer(self):
        clone = "voice_clones/x/prompt.pt"
        with mock.patch.object(tts_server, "_load_clone_for", lambda clone_id, consumer: ["prompt"]):
            r = self.client.post("/synthesise", json={"text": "hello there", "voice_clone_id": clone})
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        self.assertEqual(
            (out["engine"], out["clone"], out["renderer"], out["model"]),
            ("qwen-tts", clone, "local", "base"),
        )

    def test_stream_headers_name_engine_clone_and_local_renderer(self):
        clone = "voice_clones/x/prompt.pt"
        self.load(None)
        with mock.patch.object(tts_server, "_load_clone_for", lambda clone_id, consumer: ["prompt"]):
            r = self.client.post("/synthesise/stream", json={"text": "hi", "voice_clone_id": clone})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["x-echo-engine"], "qwen-tts")
        self.assertEqual(r.headers["x-echo-clone"], quote(clone))
        self.assertEqual(r.headers["x-echo-renderer"], "local")
        self.assertEqual(r.headers["x-echo-model"], "base")

    def test_empty_clone_id_reports_null(self):
        r = self.client.post("/synthesise", json={"text": "hello there", "speaker": "ryan", "voice_clone_id": ""})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(r.json()["clone"])
