"""The Whisper engine with a fake model and a fake VAD: no weights, no GPU, no faster-whisper."""

import ast
import asyncio
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import stt_server  # noqa: E402
from argus_cortex.gpu_wire import ResidentHealth  # noqa: E402
from argus_cortex.service import ServiceHealth  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402


class FakeBackend:
    """Records calls; 'transcribes' to the number of samples it was given."""

    instances = []

    def __init__(self):
        self.calls = []
        self.events = []
        FakeBackend.instances.append(self)

    def load(self):
        self.events.append("load")

    def to_cpu(self):
        self.events.append("to_cpu")

    def to_device(self):
        self.events.append("to_device")

    def free(self):
        self.events.append("free")

    def transcribe(self, samples, sample_rate, language, word_timestamps, vad_filter=False):
        self.calls.append(
            {"n": len(samples), "rate": sample_rate, "language": language, "words": word_timestamps, "vad": vad_filter}
        )
        dur = len(samples) / sample_rate
        seg = {"start": 0.0, "end": round(dur, 3), "text": f"heard {len(samples)} samples"}
        if word_timestamps:
            seg["words"] = [{"start": 0.0, "end": round(dur, 3), "word": " heard", "probability": 0.9}]
        return {
            "text": seg["text"],
            "language": language or "en",
            "language_probability": None if language else 0.98,
            "duration": round(dur, 3),
            "segments": [seg],
        }


def wav(seconds=1.0, rate=16000, channels=1, fmt="WAV", subtype="PCM_16", amp=0.1):
    t = np.arange(int(seconds * rate)) / rate
    tone = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    data = np.stack([tone] * channels, axis=1) if channels > 1 else tone
    buf = io.BytesIO()
    sf.write(buf, data, rate, format=fmt, subtype=subtype)
    return buf.getvalue()


class EngineTest(unittest.TestCase):
    def setUp(self):
        FakeBackend.instances.clear()
        patches = [
            mock.patch.object(stt_server, "backend_factory", FakeBackend),
            mock.patch.object(stt_server, "mgr", stt_server.ModelManager()),
            mock.patch.object(stt_server, "_slots", asyncio.Semaphore(1)),
            mock.patch.object(stt_server, "_intake", asyncio.Semaphore(stt_server.MAX_DECODES)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(stt_server.app)

    def post(self, data=None, **form):
        files = {"audio": ("clip.wav", wav() if data is None else data, "audio/wav")}
        return self.client.post("/transcribe", files=files, data={k: str(v) for k, v in form.items()})

    @property
    def backend(self):
        return FakeBackend.instances[-1]


class TranscribeTest(EngineTest):
    def test_returns_the_contract_shape_and_detects_language_when_absent(self):
        r = self.post()
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(set(body), {"text", "language", "language_probability", "duration", "segments"})
        self.assertEqual(body["language"], "en")
        self.assertEqual(body["duration"], 1.0)
        self.assertEqual(set(body["segments"][0]), {"start", "end", "text"})
        self.assertIsNone(self.backend.calls[0]["language"])

    def test_transcribe_writes_no_audio_or_transcript(self):
        """The engine stores nothing: the only disk write in the server is MP4 decode's temp file."""
        source = Path(__file__).resolve().parents[1] / "stt_server.py"
        text = source.read_text()
        self.assertEqual(text.count("fh.write("), 1)
        self.assertIn("TemporaryDirectory", text)
        r = self.post()
        self.assertEqual(r.status_code, 200, r.text)

    def test_language_is_normalised_and_passed_through(self):
        r = self.post(language="en-US")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.backend.calls[0]["language"], "en")
        self.assertIsNone(r.json()["language_probability"])

    def test_unknown_language_is_422_before_the_model_loads(self):
        r = self.post(language="klingon")
        self.assertEqual(r.status_code, 422)
        self.assertEqual(FakeBackend.instances, [])

    def test_word_timestamps(self):
        r = self.post(word_timestamps="true")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.backend.calls[0]["words"])
        self.assertIn("words", r.json()["segments"][0])

    def test_stereo_is_averaged_to_mono_and_the_rate_kept(self):
        r = self.post(wav(seconds=0.5, rate=48000, channels=2))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.backend.calls[0], {"n": 24000, "rate": 48000, "language": None, "words": False, "vad": False}
        )

    def test_flac_and_float_wav_are_read(self):
        for data in (wav(fmt="FLAC", subtype="PCM_16"), wav(subtype="FLOAT")):
            self.assertEqual(self.post(data).status_code, 200)

    def test_not_wav_or_flac_is_400(self):
        r = self.post(b"ID3\x04\x00\x00" + b"\x00" * 200)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(FakeBackend.instances, [])

    def test_other_formats_are_decoded_by_ffmpeg(self):
        # agent-composer's sidecar decoded anything; rag-chat forwards the browser's webm/opus recording as is.
        decoded = np.zeros(16000, dtype=np.float32)
        with mock.patch.object(stt_server, "ffmpeg_decode", return_value=decoded) as dec:
            r = self.post(b"\x1aE\xdf\xa3" + b"\x00" * 200)  # an EBML (webm) header
        self.assertEqual(r.status_code, 200, r.text)
        dec.assert_called_once()
        self.assertEqual(self.backend.calls[0]["n"], 16000)
        self.assertEqual(self.backend.calls[0]["rate"], 16000)

    def test_wav_does_not_go_through_ffmpeg(self):
        with mock.patch.object(stt_server, "ffmpeg_decode") as dec:
            self.assertEqual(self.post().status_code, 200)
        dec.assert_not_called()

    def test_input_formats_none_means_wav_or_flac_only(self):
        with mock.patch.object(stt_server, "INPUT_FORMATS", ""), mock.patch.object(stt_server, "ffmpeg_decode") as dec:
            r = self.post(b"\x1aE\xdf\xa3" + b"\x00" * 200)
        self.assertEqual(r.status_code, 400)
        dec.assert_not_called()
        self.assertEqual(FakeBackend.instances, [])

    def test_language_as_a_query_parameter(self):
        # agent-composer's sidecar took ?language=, and rag-chat sends it there.
        files = {"audio": ("clip.wav", wav(), "audio/wav")}
        r = self.client.post("/transcribe?language=de-DE", files=files)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.backend.calls[0]["language"], "de")

    def test_the_form_field_wins_over_the_query_parameter(self):
        files = {"audio": ("clip.wav", wav(), "audio/wav")}
        r = self.client.post("/transcribe?language=de", files=files, data={"language": "fr"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.backend.calls[0]["language"], "fr")

    def test_an_unknown_query_language_is_422(self):
        files = {"audio": ("clip.wav", wav(), "audio/wav")}
        self.assertEqual(self.client.post("/transcribe?language=klingon", files=files).status_code, 422)

    def test_upload_over_the_cap_is_413_and_never_loads(self):
        with mock.patch.object(stt_server, "MAX_UPLOAD_BYTES", 1000):
            r = self.post(wav(seconds=1.0))
        self.assertEqual(r.status_code, 413)
        self.assertEqual(FakeBackend.instances, [])

    def test_audio_over_the_duration_cap_is_413(self):
        with mock.patch.object(stt_server, "MAX_SECONDS", 0.5):
            r = self.post(wav(seconds=1.0))
        self.assertEqual(r.status_code, 413)

    def test_busy_is_503_with_retry_after(self):
        with (
            mock.patch.object(stt_server, "_slots", asyncio.Semaphore(0)),
            mock.patch.object(stt_server, "QUEUE_TIMEOUT_S", 0.01),
        ):
            r = self.post()
        self.assertEqual(r.status_code, 503)
        self.assertIn("Retry-After", r.headers)

    def test_a_full_decode_intake_is_503_and_decodes_nothing(self):
        # Shared with /transcriptions: at most STT_MAX_DECODES decodes (maybe ffmpeg processes) at once.
        with (
            mock.patch.object(stt_server, "_intake", asyncio.Semaphore(0)),
            mock.patch.object(stt_server, "QUEUE_TIMEOUT_S", 0.01),
            mock.patch.object(stt_server, "decode_audio_bytes") as dec,
        ):
            r = self.post()
        self.assertEqual(r.status_code, 503)
        self.assertIn("Retry-After", r.headers)
        self.assertIn("decode", r.json()["error"])
        dec.assert_not_called()
        self.assertEqual(FakeBackend.instances, [])

    def test_a_full_decode_intake_is_503_before_the_upload_is_read_into_memory(self):
        # read_upload holds up to STT_MAX_UPLOAD_BYTES per request: it is bounded by the same permits as the decode.
        with (
            mock.patch.object(stt_server, "_intake", asyncio.Semaphore(0)),
            mock.patch.object(stt_server, "QUEUE_TIMEOUT_S", 0.01),
            mock.patch.object(stt_server, "read_upload") as read,
        ):
            r = self.post()
        self.assertEqual(r.status_code, 503)
        self.assertIn("decode", r.json()["error"])
        read.assert_not_called()

    def test_the_decode_slot_is_given_back(self):
        with (
            mock.patch.object(stt_server, "_intake", asyncio.Semaphore(1)),
            mock.patch.object(stt_server, "MAX_UPLOAD_BYTES", 40_000),
        ):
            self.assertEqual(self.post(b"not audio at all").status_code, 400)
            self.assertEqual(self.post(wav(seconds=2.0)).status_code, 413)  # refused by read_upload, slot returned
            self.assertEqual(self.post().status_code, 200)

    def test_model_load_failure_is_503(self):
        class Broken(FakeBackend):
            def load(self):
                raise RuntimeError("CUDA failed with error out of memory")

        with mock.patch.object(stt_server, "backend_factory", Broken):
            r = self.post()
        self.assertEqual(r.status_code, 503)
        self.assertEqual(stt_server.mgr.state, stt_server.ModelState.ERROR)

    def test_a_backend_factory_that_raises_leaves_error_not_loading(self):
        def boom():
            raise RuntimeError("no such device")

        with mock.patch.object(stt_server, "backend_factory", boom):
            r = self.post()
        self.assertEqual(r.status_code, 503)
        self.assertEqual(stt_server.mgr.state, stt_server.ModelState.ERROR)
        self.assertEqual(stt_server.mgr.error, "no such device")
        self.assertEqual(self.client.get("/health").json()["model_state"], "error")

    def test_a_failed_load_is_freed_before_the_retry(self):
        class BrokenOnce(FakeBackend):
            def load(self):
                super().load()
                if len(FakeBackend.instances) == 1:
                    raise RuntimeError("CUDA failed with error out of memory")

        with mock.patch.object(stt_server, "backend_factory", BrokenOnce):
            self.assertEqual(self.post().status_code, 503)
            self.assertEqual(self.post().status_code, 200, "the retry loads a fresh backend")
        failed, fresh = FakeBackend.instances
        self.assertEqual(failed.events, ["load", "free"])
        self.assertEqual(fresh.events, ["load"])


class HealthTest(EngineTest):
    def test_health_is_resident_health_and_advertises_stt(self):
        body = self.client.get("/health").json()
        ResidentHealth.model_validate(body)
        self.assertEqual(body["capabilities"], ["stt"])
        self.assertEqual(body["engine"], "whisper")  # clients key on it (docs/api.md)
        self.assertEqual(body["model_state"], "unloaded")
        self.assertEqual(FakeBackend.instances, [])  # health loads nothing

    def test_health_is_service_health_and_keeps_every_earlier_field(self):
        body = self.client.get("/health").json()
        health = ServiceHealth.model_validate(body)
        self.assertEqual((health.service, health.status, health.capability_names), ("argus-echo", "ok", ("stt",)))
        self.assertIs(body["checks"]["model"]["ok"], True)
        before = {
            "status",
            "engine",
            "model",
            "revision",
            "device",
            "compute_type",
            "capabilities",
            "model_state",
            "busy",
            "idle_s",
            "keep_alive_gpu",
            "keep_alive_cpu",
            "streams",
            "gpu",
            "image",
        }
        self.assertLessEqual(before, set(body))  # what clients read before it was a ServiceHealth
        self.assertIs(body["busy"], False)  # ResidentHealth's fields stay top-level

    def test_health_lists_the_languages_whisper_accepts(self):
        languages = self.client.get("/health").json()["languages"]
        self.assertEqual(languages, sorted(languages))
        self.assertLessEqual({"en", "de", "zh", "yue"}, set(languages))
        for code in languages:
            self.assertEqual(stt_server.normalise_language(code), code)

    def test_loading_is_still_503_with_the_body_it_always_had(self):
        with mock.patch.object(stt_server.mgr, "state", stt_server.ModelState.LOADING):
            r = self.client.get("/health")
        self.assertEqual((r.status_code, r.json()), (503, {"status": "loading"}))

    def test_a_failed_load_is_degraded_and_still_200_with_its_error(self):
        with (
            mock.patch.object(stt_server.mgr, "state", stt_server.ModelState.ERROR),
            mock.patch.object(stt_server.mgr, "error", "load failed"),
        ):
            r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)  # argus-iris raises on anything else
        body = r.json()
        self.assertEqual((body["status"], body["model_state"], body["error"]), ("degraded", "error", "load failed"))
        self.assertIs(body["checks"]["model"]["ok"], False)

    def test_health_reports_the_image_and_runtime_libraries(self):
        import importlib.metadata

        versions = {
            "faster-whisper": "1.2.1",
            "ctranslate2": "4.9.0",
            "nvidia-cublas-cu12": "12.4.5.8",
            "nvidia-cudnn-cu12": "9.1.0.70",
            "numpy": "2.4.6",
        }
        stt_server._runtime.cache_clear()
        self.addCleanup(stt_server._runtime.cache_clear)
        with (
            mock.patch.object(importlib.metadata, "version", lambda name: versions[name]),
            mock.patch.object(stt_server, "ECHO_VERSION", "0.3.0"),
            mock.patch.object(stt_server, "ECHO_REVISION", "abc"),
        ):
            image = self.client.get("/health").json()["image"]
        self.assertEqual((image["version"], image["revision"]), ("0.3.0", "abc"))
        self.assertEqual(image["runtime"], {"python": image["runtime"]["python"], **versions})


class LifecycleTest(EngineTest):
    def test_load_evict_wake_unload(self):
        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu = m.keep_alive_cpu = -1  # no timers
            with mock.patch.object(stt_server, "DEVICE", "cuda"):
                async with m.lease():
                    self.assertEqual(m.state, stt_server.ModelState.GPU)
                    self.assertFalse(await m.evict())  # a held lease defers it
                    self.assertFalse(await m.unload())
                self.assertTrue(await m.evict())
                self.assertEqual(m.state, stt_server.ModelState.CPU)
                await m.ensure_loaded()
                self.assertEqual(m.state, stt_server.ModelState.GPU)
                self.assertTrue(await m.unload())
            self.assertEqual(self.backend.events, ["load", "to_cpu", "to_device", "free"])
            self.assertEqual(m.state, stt_server.ModelState.UNLOADED)

        asyncio.run(go())

    def test_forced_unload_waits_for_leases_before_freeing(self):
        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu = m.keep_alive_cpu = -1  # no timers
            backend = await m.acquire()
            unload = asyncio.create_task(m.unload(force=True))
            await asyncio.sleep(0.05)
            # The lease still holds the backend: nothing is freed and no second backend can be built meanwhile.
            self.assertEqual(backend.events, ["load"])
            self.assertFalse(unload.done())
            second = asyncio.create_task(m.acquire())
            await asyncio.sleep(0.05)
            self.assertEqual(len(FakeBackend.instances), 1)
            m.release()
            self.assertTrue(await unload)
            self.assertEqual(backend.events, ["load", "free"])
            await second
            self.assertEqual(len(FakeBackend.instances), 2)
            m.release()

        asyncio.run(go())

    def test_forced_unload_frees_nothing_while_a_lease_outlives_the_wait(self):
        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu = m.keep_alive_cpu = -1
            backend = await m.acquire()
            with mock.patch.object(stt_server, "FORCE_UNLOAD_WAIT_S", 0.05):
                self.assertFalse(await m.unload(force=True))
            self.assertEqual(backend.events, ["load"])
            self.assertEqual(m.state, stt_server.ModelState.GPU)
            self.assertEqual(m.active, 1)
            m.release()

        asyncio.run(go())

    def test_idle_gpu_moves_to_ram_then_frees(self):
        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu, m.keep_alive_cpu = 0.01, 0.01
            with mock.patch.object(stt_server, "DEVICE", "cuda"):
                async with m.lease():
                    pass
                for _ in range(100):
                    if m.state == stt_server.ModelState.UNLOADED:
                        break
                    await asyncio.sleep(0.01)
            self.assertEqual(m.state, stt_server.ModelState.UNLOADED)
            self.assertEqual(self.backend.events, ["load", "to_cpu", "free"])

        asyncio.run(go())

    def test_the_eviction_loop_does_not_start_a_second_one(self):
        def loops():
            return [t for t in asyncio.all_tasks() if t.get_coro().__name__ == "_eviction_loop" and not t.done()]

        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu, m.keep_alive_cpu = 0.01, 60  # the loop then waits out its CPU phase
            with mock.patch.object(stt_server, "DEVICE", "cuda"):
                async with m.lease():
                    pass
                for _ in range(100):
                    if m.state == stt_server.ModelState.CPU:
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.01)
                self.assertEqual(m.state, stt_server.ModelState.CPU)
                self.assertEqual(loops(), [m._evict_task])
                await m.unload()
                await asyncio.sleep(0)
                self.assertEqual(loops(), [])

        asyncio.run(go())

    def test_a_cancelled_request_keeps_its_slot_and_lease_until_the_thread_ends(self):
        started, finish = threading.Event(), threading.Event()

        class Slow(FakeBackend):
            def transcribe(self, *args, **kwargs):
                started.set()
                finish.wait(5)
                return super().transcribe(*args, **kwargs)

        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu = m.keep_alive_cpu = -1
            request = asyncio.create_task(stt_server.run_transcription(np.zeros(1600, np.float32), 16000, None, False))
            try:
                while not started.is_set():
                    await asyncio.sleep(0.005)
                request.cancel()
                await asyncio.sleep(0.05)
                # The thread still runs on the backend: its slot and lease are still held, so nothing can unload it.
                self.assertEqual(m.active, 1)
                self.assertTrue(stt_server._slots.locked())
                self.assertFalse(await m.unload())
                self.assertFalse(request.done())
            finally:
                finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await request
            self.assertEqual(m.active, 0)
            self.assertFalse(stt_server._slots.locked())
            self.assertEqual(len(self.backend.calls), 1)

        with mock.patch.object(stt_server, "backend_factory", Slow):
            asyncio.run(go())

    def test_a_cancelled_upload_keeps_its_decode_slot_until_the_decode_thread_ends(self):
        # Otherwise clients that hang up mid-decode run more than STT_MAX_DECODES decodes (and ffmpegs) at once.
        from starlette.datastructures import UploadFile

        started, finish = threading.Event(), threading.Event()
        real_decode = stt_server.decode_audio_bytes

        def slow_decode(data):
            started.set()
            finish.wait(5)
            return real_decode(data)

        async def go():
            upload = UploadFile(io.BytesIO(wav()), filename="clip.wav")
            request = asyncio.create_task(stt_server.transcribe(upload, None, False, None))
            try:
                while not started.is_set():
                    await asyncio.sleep(0.005)
                request.cancel()
                await asyncio.sleep(0.05)
                self.assertTrue(stt_server._intake.locked())  # the decode still runs: its slot is still taken
                self.assertFalse(request.done())
            finally:
                finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await request
            self.assertFalse(stt_server._intake.locked())

        with (
            mock.patch.object(stt_server, "_intake", asyncio.Semaphore(1)),
            mock.patch.object(stt_server, "decode_audio_bytes", slow_decode),
        ):
            asyncio.run(go())

    def test_a_failing_free_still_detaches_the_backend_and_the_next_lease_builds_a_fresh_one(self):
        class BadFree(FakeBackend):
            def free(self):
                super().free()
                raise RuntimeError("CUDA error: an illegal memory access")

        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu = m.keep_alive_cpu = -1
            await m.ensure_loaded()
            broken = self.backend
            self.assertFalse(await m.unload())
            self.assertIsNone(m.backend)
            self.assertEqual(m.state, stt_server.ModelState.ERROR)
            async with m.lease() as backend:
                self.assertIsNot(backend, broken)
            self.assertEqual(len(FakeBackend.instances), 2)

        with mock.patch.object(stt_server, "backend_factory", BadFree):
            asyncio.run(go())

    def test_admin_unload_reports_error_when_free_fails(self):
        class BadFree(FakeBackend):
            def free(self):
                super().free()
                raise RuntimeError("CUDA error: an illegal memory access")

        with (
            mock.patch.object(stt_server, "backend_factory", BadFree),
            mock.patch.dict(os.environ, {"ARGUS_ADMIN_TOKEN": "test-admin-token"}),
        ):
            asyncio.run(stt_server.mgr.ensure_loaded())
            r = self.client.post("/admin/unload", headers={"Authorization": "Bearer test-admin-token"})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "error")
        self.assertFalse(body["unloaded"])
        self.assertEqual(body["model_state"], "error")

    def test_a_failed_move_to_ram_frees_the_backend_and_the_eviction_loop_ends_cleanly(self):
        class BadMove(FakeBackend):
            def to_cpu(self):
                raise RuntimeError("CUDA error: out of memory")

        async def go():
            m = stt_server.mgr
            m.keep_alive_gpu, m.keep_alive_cpu = 0.01, 60
            with mock.patch.object(stt_server, "DEVICE", "cuda"):
                async with m.lease():
                    pass
                for _ in range(100):
                    if "free" in self.backend.events:
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.01)
            self.assertEqual(self.backend.events, ["load", "free"])
            self.assertIsNone(m.backend)
            self.assertTrue(m._evict_task.done())
            self.assertIsNone(m._evict_task.exception())

        with mock.patch.object(stt_server, "backend_factory", BadMove):
            asyncio.run(go())


#: The suite's dev opt-out for /admin/* (argus-cortex admin_bearer): the flag, a loopback listener, a loopback publish.
DEV_OPT_OUT = {"ARGUS_ADMIN_INSECURE": "1", "UVICORN_HOST": "127.0.0.1", "ARGUS_PUBLISHED_BIND": "127.0.0.1"}


class AdminAuthTest(EngineTest):
    ROUTES = ("/admin/evict", "/admin/unload", "/admin/wake")

    def test_closed_when_token_unset(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": ""}):
            for route in self.ROUTES:
                self.assertEqual(self.client.post(route).status_code, 503, route)

    def test_the_dev_opt_out_opens_only_on_a_loopback_listener_published_on_loopback(self):
        # argus-cortex's admin_bearer: the flag alone opens nothing (the image listens on every interface).
        flag = {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": "1", "UVICORN_HOST": "", "ARGUS_PUBLISHED_BIND": ""}
        loopback = {"UVICORN_HOST": "127.0.0.1", "ARGUS_PUBLISHED_BIND": "127.0.0.1"}
        closed = (
            flag,
            {**flag, "UVICORN_HOST": "0.0.0.0", "ARGUS_PUBLISHED_BIND": "127.0.0.1"},
            {**flag, "UVICORN_HOST": "127.0.0.1"},
            {**flag, **loopback, "ARGUS_ADMIN_INSECURE": "true"},
        )
        for env in closed:
            with mock.patch.dict("os.environ", env):
                for route in self.ROUTES:
                    self.assertEqual(self.client.post(route).status_code, 503, (route, env))
        with mock.patch.dict("os.environ", {**flag, **loopback}):
            for route in self.ROUTES:
                self.assertEqual(self.client.post(route).status_code, 200, route)

    def test_token_required_when_set(self):
        # A fresh token each run: no credential-shaped literal in the repo for a scanner (or a person) to reuse.
        # ARGUS_ADMIN_INSECURE is cleared too: an ambient "1" would take the open dependency instead of the
        # fail-closed one this test is about.
        token = secrets.token_urlsafe(16)
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": token, "ARGUS_ADMIN_INSECURE": ""}):
            for route in self.ROUTES:
                self.assertEqual(self.client.post(route).status_code, 401, route)
                wrong = {"Authorization": f"Bearer {token}x"}
                self.assertEqual(self.client.post(route, headers=wrong).status_code, 401, route)
                ok = {"Authorization": f"Bearer {token}"}
                self.assertEqual(self.client.post(route, headers=ok).status_code, 200, route)

    def test_token_wins_over_insecure(self):
        token = secrets.token_urlsafe(16)
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": token, "ARGUS_ADMIN_INSECURE": "1"}):
            for route in self.ROUTES:
                self.assertEqual(self.client.post(route).status_code, 401, route)

    def test_no_fail_open_admin_bearer(self):
        # dev defines `_admin_open = bearer(..., open_when_unset=True)` beside the closed dependency.
        hits = _fail_open_admin_lines(Path(stt_server.__file__).read_text())
        self.assertEqual(hits, [])


def _fail_open_admin_lines(source: str) -> list[int]:
    """Lines that assign `_admin_open`, or call ``bearer`` anywhere without it being provably closed."""
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if _binds_admin_open(node) or (isinstance(node, ast.Call) and _is_fail_open_bearer(node))
    )


def _binds_admin_open(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(_names_admin_open(target) for target in node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return _names_admin_open(node.target)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return _names_admin_open(node.target)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return any(_names_admin_open(item.optional_vars) for item in node.items if item.optional_vars is not None)
    if isinstance(node, ast.ExceptHandler):
        return node.name is not None and node.name == "_admin_open"
    if isinstance(node, ast.Import):
        return any(
            alias.asname == "_admin_open" or (alias.asname is None and alias.name == "_admin_open")
            for alias in node.names
        )
    if isinstance(node, ast.ImportFrom):
        return any(
            alias.asname == "_admin_open" or (alias.asname is None and alias.name == "_admin_open")
            for alias in node.names
        )
    return False


def _names_admin_open(target: ast.AST) -> bool:
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_names_admin_open(element) for element in target.elts)
    if isinstance(target, ast.Starred):
        return _names_admin_open(target.value)
    if isinstance(target, ast.Attribute):  # app.state._admin_open = ...
        return target.attr == "_admin_open"
    if isinstance(target, ast.Subscript):  # globals()["_admin_open"] = ...
        return isinstance(target.slice, ast.Constant) and target.slice.value == "_admin_open"
    return isinstance(target, ast.Name) and target.id == "_admin_open"


def _is_fail_open_bearer(node: ast.Call) -> bool:
    """A ``bearer(...)`` call that isn't provably closed: only a literal ``False`` for ``open_when_unset``, or leaving it
    out, is. A variable, a second positional argument or an unpacked ``*args`` / ``**kwargs`` can't be read here."""
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    if name != "bearer":
        return False
    if len(node.args) > 1 or any(isinstance(arg, ast.Starred) for arg in node.args):
        return True
    return any(
        kw.arg is None
        or (kw.arg == "open_when_unset" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False))
        for kw in node.keywords
    )


#: Sources the guard must flag: a fail-open bearer anywhere (a call made per request opens /admin just the same),
#: and every way to bind `_admin_open`.
_FAIL_OPEN = {
    "call in a function body": "async def _require_admin(conn):\n    await bearer('K', open_when_unset=True)(conn)\n",
    "call in a lambda body": "f = lambda conn: bearer('K', open_when_unset=True)(conn)\n",
    "decorator": "@router.post('/admin/x', dependencies=[Depends(bearer('K', open_when_unset=True))])\n"
    "async def x():\n    pass\n",
    "default": "async def x(_=Depends(bearer('K', open_when_unset=True))):\n    pass\n",
    "kw-only default": "async def x(*, _=Depends(bearer('K', open_when_unset=True))):\n    pass\n",
    "return annotation": "def x() -> bearer('K', open_when_unset=True):\n    pass\n",
    "lambda default": "f = lambda _=bearer('K', open_when_unset=True): None\n",
    "tuple": "_admin_open, other = bearer('K'), None\n",
    "list": "[other, _admin_open] = None, bearer('K')\n",
    "starred": "*_admin_open, other = bearer('K'), None\n",
    "augmented": "_admin_open |= True\n",
    "walrus": "if (_admin_open := bearer('K')):\n    pass\n",
    "attribute": "app.state._admin_open = bearer('K')\n",
    "subscript": "globals()['_admin_open'] = bearer('K')\n",
    "flag from a variable": "x = bearer('K', open_when_unset=OPEN)\n",
    "flag from an expression": "x = bearer('K', open_when_unset=os.getenv('OPEN') == '1')\n",
    "truthy flag": "x = bearer('K', open_when_unset=1)\n",
    "positional flag": "x = bearer('K', True)\n",
    "unpacked arguments": "x = bearer(*args)\n",
    "unpacked keywords": "x = bearer('K', **options)\n",
    "for loop": "for _admin_open in []:\n    pass\n",
    "async for": "async def f():\n    async for _admin_open in []:\n        pass\n",
    "with optional_vars": "with x() as _admin_open:\n    pass\n",
    "async with optional_vars": "async def f():\n    async with x() as _admin_open:\n        pass\n",
    "except handler": "try:\n    pass\nexcept Exception as _admin_open:\n    pass\n",
    "import": "import _admin_open\n",
    "import as": "import other as _admin_open\n",
    "import from": "from m import _admin_open\n",
    "import from as": "from m import other as _admin_open\n",
}

#: Sources it must pass: a bearer that refuses while the token is unset, wherever it is made.
_CLOSED = {
    "closed bearer": "_admin_closed = bearer('K', open_when_unset=False)\n",
    "default closed bearer": "_admin_closed = bearer('K')\n",
    "closed call in a function body": "async def _require_admin(conn):\n    await bearer('K')(conn)\n",
}


def test_the_fail_open_guard_sees_every_call_and_binding() -> None:
    for case, source in _FAIL_OPEN.items():
        assert _fail_open_admin_lines(source), case
    for case, source in _CLOSED.items():
        assert _fail_open_admin_lines(source) == [], case


class LanguageTest(unittest.TestCase):
    def test_normalise(self):
        self.assertIsNone(stt_server.normalise_language(None))
        self.assertIsNone(stt_server.normalise_language("  "))
        self.assertEqual(stt_server.normalise_language("EN"), "en")
        self.assertEqual(stt_server.normalise_language("pt_BR"), "pt")
        self.assertEqual(stt_server.normalise_language("haw"), "haw")
        with self.assertRaises(stt_server.LanguageError):
            stt_server.normalise_language("xx")


class EndpointerTest(unittest.TestCase):
    def make(self, **kw):
        args = {"threshold": 0.5, "min_speech": 3, "min_silence": 4, "max_frames": 50, **kw}
        return stt_server.Endpointer(**args)

    def run_probs(self, ep, probs):
        return [(i, e) for i, p in enumerate(probs) if (e := ep.feed(p))]

    def test_speech_then_silence(self):
        events = self.run_probs(self.make(), [0.1] * 5 + [0.9] * 10 + [0.1] * 6)
        self.assertEqual(events, [(7, "start"), (18, "end")])

    def test_a_blip_shorter_than_min_speech_is_not_an_utterance(self):
        self.assertEqual(self.run_probs(self.make(), [0.9, 0.9, 0.1, 0.9, 0.1] * 3), [])

    def test_a_pause_shorter_than_min_silence_does_not_end_it(self):
        events = self.run_probs(self.make(), [0.9] * 5 + [0.1] * 3 + [0.9] * 5 + [0.1] * 4)
        self.assertEqual([e for _, e in events], ["start", "end"])

    def test_hysteresis_band_neither_extends_nor_resets_silence(self):
        # 0.4 sits between neg_threshold (0.35) and threshold: it does not count as silence
        events = self.run_probs(self.make(), [0.9] * 3 + [0.4] * 10)
        self.assertEqual([e for _, e in events], ["start"])

    def test_max_frames_forces_an_end(self):
        events = self.run_probs(self.make(max_frames=10), [0.9] * 20)
        self.assertEqual([e for _, e in events], ["start", "end", "start", "end"])


def loud_vad():
    """Fake VAD: a frame is speech when it is loud."""
    return lambda frame: 0.95 if float(np.abs(frame).mean()) > 0.05 else 0.02


def pcm(seconds, amp):
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    return (amp * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()


class StreamTest(EngineTest):
    def setUp(self):
        super().setUp()
        for p in (
            mock.patch.object(stt_server, "vad_factory", loud_vad),
            mock.patch.object(stt_server, "STREAM_PARTIAL_S", 0.5),
            mock.patch.object(stt_server, "STREAM_MIN_SILENCE_MS", 300),
        ):
            p.start()
            self.addCleanup(p.stop)

    def collect(self, ws, until):
        out = []
        while True:
            msg = ws.receive_json()
            out.append(msg)
            if msg["type"] in until:
                return out

    def test_speech_then_silence_gives_partials_then_a_final(self):
        with self.client.websocket_connect("/transcribe/stream") as ws:
            ready = ws.receive_json()
            self.assertEqual(
                (ready["type"], ready["sample_rate"], ready["audio_format"]), ("ready", 16000, "pcm_s16le")
            )
            ws.send_text(json.dumps({"type": "start", "language": "en", "word_timestamps": True}))
            ws.send_bytes(pcm(1.0, 0.0))
            for _ in range(10):  # 1.5 s of speech in 150 ms messages
                ws.send_bytes(pcm(0.15, 0.5))
            ws.send_bytes(pcm(0.6, 0.0))
            msgs = self.collect(ws, {"final"})
        partials = [m for m in msgs if m["type"] == "partial"]
        final = msgs[-1]
        self.assertGreaterEqual(len(partials), 1)
        self.assertAlmostEqual(final["start"], 1.0 - 0.2, delta=0.05)  # 200 ms of pre-roll before the onset
        self.assertGreater(final["end"], 2.5)
        self.assertEqual(final["language"], "en")
        self.assertGreaterEqual(final["segments"][0]["start"], final["start"])  # stream-relative times
        self.assertIn("words", final["segments"][0])
        self.assertTrue(all(c["language"] == "en" and c["words"] for c in self.backend.calls))

    def test_a_partial_that_finds_no_slot_is_skipped_and_the_utterance_still_ends_in_a_final(self):
        real = stt_server.run_transcription
        attempts = []

        async def first_call_busy(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:  # the first call is a partial, made while speech goes on
                raise stt_server.Busy()
            return await real(*args, **kwargs)

        with (
            mock.patch.object(stt_server, "run_transcription", first_call_busy),
            self.client.websocket_connect("/transcribe/stream") as ws,
        ):
            ws.receive_json()
            ws.send_bytes(pcm(0.5, 0.0))
            for _ in range(10):
                ws.send_bytes(pcm(0.15, 0.5))
            ws.send_bytes(pcm(0.6, 0.0))
            msgs = self.collect(ws, {"final", "error"})
        self.assertEqual(msgs[-1]["type"], "final", msgs)
        self.assertGreater(len(attempts), 1)

    def test_end_flushes_the_open_utterance_and_closes(self):
        with self.client.websocket_connect("/transcribe/stream") as ws:
            ws.receive_json()
            ws.send_bytes(pcm(0.4, 0.5)[:-3])  # an odd byte count is carried over, not refused
            ws.send_text(json.dumps({"type": "end"}))
            msgs = self.collect(ws, {"final"})
        self.assertEqual(msgs[-1]["type"], "final")
        self.assertEqual(self.backend.calls[0]["n"], 13 * stt_server.VAD_FRAME)
        self.assertEqual(msgs[-1]["end"], round(13 * stt_server.VAD_FRAME / stt_server.SAMPLE_RATE, 3))

    def test_silence_only_sends_nothing_and_loads_nothing(self):
        with self.client.websocket_connect("/transcribe/stream") as ws:
            ws.receive_json()
            ws.send_bytes(pcm(2.0, 0.0))
            ws.send_text(json.dumps({"type": "end"}))
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()
        self.assertEqual(FakeBackend.instances, [])

    def test_bad_language_and_bad_control_messages_are_errors(self):
        for msg in ({"type": "start", "language": "klingon"}, {"type": "nope"}):
            with self.client.websocket_connect("/transcribe/stream") as ws:
                ws.receive_json()
                ws.send_text(json.dumps(msg))
                self.assertEqual(ws.receive_json()["type"], "error")

    def test_oversized_frame_is_refused(self):
        with (
            mock.patch.object(stt_server, "STREAM_MAX_MESSAGE_BYTES", 1024),
            self.client.websocket_connect("/transcribe/stream") as ws,
        ):
            ws.receive_json()
            ws.send_bytes(b"\x00" * 2048)
            self.assertEqual(ws.receive_json()["type"], "error")

    def test_session_limit(self):
        with (
            mock.patch.object(stt_server, "STREAM_MAX_SESSIONS", 1),
            self.client.websocket_connect("/transcribe/stream") as ws,
        ):
            ws.receive_json()
            with self.client.websocket_connect("/transcribe/stream") as ws2:
                self.assertEqual(ws2.receive_json()["type"], "error")

    def test_an_idle_open_stream_holds_no_lease_so_keep_alive_and_admin_can_unload(self):
        """A stream takes the model lease only while it transcribes: between utterances, and inside one while it
        waits for more audio, keep-alive may demote the model and /admin/unload may free it."""
        frames = []
        base_vad = loud_vad()

        def counting_vad():
            def vad(frame):
                frames.append(1)
                return base_vad(frame)

            return vad

        def wait_for(cond, what):
            for _ in range(200):
                if cond():
                    return
                time.sleep(0.01)
            self.fail(f"timed out waiting for {what}")

        m = stt_server.mgr
        m.keep_alive_gpu, m.keep_alive_cpu = 0.05, -1  # demote soon after the last use; never free on a timer
        frame_bytes = 2 * stt_server.VAD_FRAME
        with (
            mock.patch.object(stt_server, "vad_factory", counting_vad),
            mock.patch.object(stt_server, "STREAM_PARTIAL_S", 0),  # no partials: no lease mid-utterance
            mock.patch.object(stt_server, "DEVICE", "cuda"),
            mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "", **DEV_OPT_OUT}),
            self.client.websocket_connect("/transcribe/stream") as ws,
        ):
            ws.receive_json()
            ws.send_bytes(pcm(0.3, 0.0) + pcm(0.6, 0.5) + pcm(0.6, 0.0))
            self.assertEqual(self.collect(ws, {"final", "error"})[-1]["type"], "final")

            # Between utterances: keep-alive moves the model to RAM while the stream stays open.
            wait_for(lambda: m.state == stt_server.ModelState.CPU, "keep-alive to demote the model")
            self.assertEqual(m.active, 0)

            # Inside an utterance, waiting for the rest of it: still no lease, so /admin/unload frees the model.
            speech = pcm(0.6, 0.5)
            seen = len(frames) + len(speech) // frame_bytes
            ws.send_bytes(speech)
            wait_for(lambda: len(frames) >= seen, "the server to read the speech")
            self.assertEqual(m.active, 0)
            r = self.client.post("/admin/unload")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(m.state, stt_server.ModelState.UNLOADED)

            # The stream goes on: the utterance ends, the model loads again and the final arrives.
            ws.send_bytes(pcm(0.6, 0.0))
            self.assertEqual(self.collect(ws, {"final", "error"})[-1]["type"], "final")
        self.assertEqual(len(FakeBackend.instances), 2)
        self.assertEqual(FakeBackend.instances[0].events, ["load", "to_cpu", "free"])


class IntSettingTest(unittest.TestCase):
    """The integer settings go through argus_cortex.settings.get_int: a value that is not an integer is the default
    (logged by name, never by value) instead of a crash at import, and the max(1, ...) bounds still hold."""

    def test_a_bad_integer_falls_back_to_the_default_and_the_bounds_hold(self):
        env = {**os.environ, "ARGUS_ENV_FILE": "off", "STT_BEAM_SIZE": "five-ish", "STT_CONCURRENCY": "0",
               "STT_MAX_DECODES": "-3"}  # fmt: skip
        code = "import stt_server as s; print(s.BEAM_SIZE, s.CONCURRENCY, s.MAX_DECODES)"
        engine = os.path.join(os.path.dirname(__file__), "..")
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=engine, env=env, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[-1].split(), ["5", "1", "1"])  # structlog's warnings go to stdout
        self.assertIn("ARGUS_ECHO_WHISPER_BEAM_SIZE", r.stdout + r.stderr)
        self.assertNotIn("five-ish", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class RealFfmpegTranscribeTest(EngineTest):
    def test_a_browser_webm_opus_recording_is_transcribed(self):
        webm = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1",
             "-ar", "48000", "-c:a", "libopus", "-f", "webm", "pipe:1"],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        r = self.client.post("/transcribe", files={"audio": ("rec.webm", webm, "audio/webm")})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertAlmostEqual(self.backend.calls[0]["n"], 16000, delta=1600)
        self.assertEqual(self.backend.calls[0]["rate"], 16000)
