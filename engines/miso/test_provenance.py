"""Synthesis names the engine, model, clone and that this engine rendered the audio locally."""

import contextlib
import unittest
from unittest import mock
from urllib.parse import quote

import miso_server as srv
import numpy as np
from fastapi.testclient import TestClient
from test_sampling_params import _Generator

PREPARED = (0, [], 0.9, 50, 30000.0)  # speaker, context, temperature, topk, max_audio_ms


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        @contextlib.asynccontextmanager
        async def _fake_hold():
            yield

        self.client = TestClient(srv.app, raise_server_exceptions=False)
        self.audio = np.zeros(240, dtype=np.float32)
        self.patches = [
            mock.patch.object(srv._mgr, "hold", _fake_hold),
            mock.patch.object(srv._mgr, "ensure_ready", mock.AsyncMock()),
            mock.patch.object(srv._mgr, "_generator", _Generator()),
            mock.patch.object(srv, "_resolve_context", return_value=(0, [], {})),
            mock.patch.object(srv, "_prepare_generation", return_value=PREPARED),
            mock.patch.object(srv, "_generate_audio", return_value=self.audio),
            mock.patch.object(srv._storage, "put", return_value="http://x/generated/voice/a.wav"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_synthesise_names_engine_model_clone_and_local_renderer(self):
        clone = "voice_clones/alice/prompt.pt"
        with mock.patch.object(srv, "_clone_refused", return_value=None):
            r = self.client.post("/synthesise", json={"text": "hello", "voice_clone_id": clone})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(
            (body["engine"], body["model"], body["clone"], body["renderer"]), ("miso", srv.MODEL_SOURCE, clone, "local")
        )

    def test_stream_headers_name_engine_model_clone_and_local_renderer(self):
        clone = "voice_clones/alice/prompt.pt"

        def _chunks(req, stop, prepared):
            yield self.audio

        with (
            mock.patch.object(srv, "_clone_refused", return_value=None),
            mock.patch.object(srv, "_generate_stream_chunks", side_effect=_chunks),
        ):
            r = self.client.post("/synthesise/stream", json={"text": "hello", "voice_clone_id": clone})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["x-echo-engine"], "miso")
        self.assertEqual(r.headers["x-echo-model"], quote(srv.MODEL_SOURCE))
        self.assertEqual(r.headers["x-echo-clone"], quote(clone))
        self.assertEqual(r.headers["x-echo-renderer"], "local")

    def test_empty_clone_id_reports_null_and_non_ascii_model_header_is_quoted(self):
        r = self.client.post("/synthesise", json={"text": "hello", "voice_clone_id": ""})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(r.json()["clone"])

        def _chunks(req, stop, prepared):
            yield self.audio

        model = "/models/café 1"
        with (
            mock.patch.object(srv, "MODEL_SOURCE", model),
            mock.patch.object(srv, "_generate_stream_chunks", side_effect=_chunks),
        ):
            stream = self.client.post("/synthesise/stream", json={"text": "hello"})
        self.assertEqual(stream.status_code, 200, stream.text)
        self.assertEqual(stream.headers["x-echo-model"], quote(model))
        self.assertEqual(stream.headers["x-echo-clone"], "")
