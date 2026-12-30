"""Clone building and import: VAD spans, the auto-transcript, clip counts,
speech metrics, the prompt-length check and malformed archives. The STT engine
(MISO_STT_URL) is stubbed with httpx.MockTransport."""

import contextlib
import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from unittest import mock

import httpx
import numpy as np
import soundfile as sf
import torch
from argus_cortex.peers import PeerRefused
from fastapi.testclient import TestClient

import miso_server as srv
from generator import Segment
from test_utterance_shaping import _stub_generator

SR = 24000


def _archive(prompt: dict, meta=None) -> bytes:
    """A clone archive in the current format: prompt.safetensors (+ meta.json).

    Tensors in ``prompt`` become safetensors tensors; anything else goes in the
    string metadata header as str(value), as a hand-made archive might."""
    from safetensors.torch import save

    tensors = {k: v.contiguous() for k, v in prompt.items() if torch.is_tensor(v)}
    metadata = {k: str(v) for k, v in prompt.items() if not torch.is_tensor(v)}
    return _zip({"prompt.safetensors": save(tensors, metadata=metadata or None)}, meta)


def _legacy_archive(prompt_pt: bytes, meta=None) -> bytes:
    return _zip({"prompt.pt": prompt_pt}, meta)


def _zip(members: dict, meta=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        if meta is not None:
            zf.writestr("meta.json", meta if isinstance(meta, (bytes, str)) else json.dumps(meta))
    return buf.getvalue()


class _LocalStorageCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.storage = srv.LocalStorage(self.tmp.name, "http://x")
        patcher = mock.patch.object(srv, "_storage", self.storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        srv._clone_cache.clear()
        self.addCleanup(srv._clone_cache.clear)


class VadSpansTest(unittest.TestCase):
    def test_close_segments_are_merged_not_duplicated(self):
        ts = [{"start": 0.5, "end": 1.0}, {"start": 1.1, "end": 1.6}]
        self.assertEqual(srv._padded_speech_spans(ts, 0.1, SR, 3 * SR), [(int(0.4 * SR), int(1.7 * SR))])

    def test_distant_segments_stay_apart_and_clamp_to_the_clip(self):
        ts = [{"start": 0.05, "end": 0.5}, {"start": 2.0, "end": 2.95}]
        self.assertEqual(srv._padded_speech_spans(ts, 0.1, SR, 3 * SR), [(0, int(0.6 * SR)), (int(1.9 * SR), 3 * SR)])

    def test_preprocess_keeps_each_sample_once(self):
        ramp = torch.linspace(-0.5, 0.5, 3 * SR)
        ts = [{"start": 0.5, "end": 1.0}, {"start": 1.1, "end": 1.6}]
        with mock.patch.object(srv, "_load_audio_24k_mono", return_value=ramp), mock.patch.object(
            srv, "_get_vad_model", return_value=None
        ), mock.patch("silero_vad.get_speech_timestamps", return_value=ts), mock.patch.object(
            srv, "REF_PREPROCESS", True
        ):
            _samples, report = srv._preprocess_reference("clip.wav")
        self.assertIn("vad_trim", report["applied"])
        self.assertEqual(report["kept_seconds"], 1.3)  # 0.4 s … 1.7 s, not 0.7 s + 0.7 s


class QuickMetricsTest(unittest.TestCase):
    def _metrics(self, timestamps):
        wav = torch.zeros(1, 2 * 16000)
        with mock.patch("torchaudio.load", return_value=(wav, 16000)), mock.patch.object(
            srv, "_get_vad_model", return_value=None
        ), mock.patch("silero_vad.get_speech_timestamps", **timestamps):
            return srv._quick_clip_metrics("clip.wav")

    def test_no_speech_reports_zero_speech_seconds(self):
        m = self._metrics({"return_value": []})
        self.assertIn("vad_no_speech", m["flags"])
        self.assertEqual(m["speech_seconds"], 0.0)
        self.assertEqual(m["raw_seconds"], 2.0)

    def test_vad_failure_leaves_speech_seconds_unmeasured(self):
        m = self._metrics({"side_effect": RuntimeError("vad broke")})
        self.assertIsNone(m["speech_seconds"])
        self.assertEqual(m["raw_seconds"], 2.0)


class AnalyzeClipsTest(unittest.TestCase):
    def test_a_clip_whose_snr_could_not_be_measured_ranks_last(self):
        # argus_cortex.clamp01(nan) is 0.0; the old _clamp01 gave 1.0, so the clip ranked as the cleanest one.
        good = {"flags": [], "raw_seconds": 8.0, "peak": 0.5, "clip_ratio": 0.0, "speech_seconds": 8.0}

        def metrics(path):
            return {**good, "flags": [], "snr_db": float("nan") if path == "nan" else 30.0}

        with mock.patch.object(srv, "_quick_clip_metrics", side_effect=metrics):
            out = srv._analyze_clips(["good1", "nan", "good2"], ["good1", "nan", "good2"])
        self.assertEqual(out["order"][-1], 1)
        self.assertLess(out["clips"][1]["score"], out["clips"][0]["score"])

    def test_a_clip_with_no_speech_is_flagged_very_short_and_not_recommended(self):
        # speech_seconds 0.0 is a measurement (VAD found nothing), not a missing value.
        def metrics(path):
            speech = 0.0 if path == "silent" else 8.0
            return {"flags": [], "raw_seconds": 8.0, "peak": 0.5, "clip_ratio": 0.0, "speech_seconds": speech}

        with mock.patch.object(srv, "_quick_clip_metrics", side_effect=metrics), mock.patch.object(
            srv, "ANALYZE_SCORE_THRESHOLD", 0
        ):
            out = srv._analyze_clips(["good", "silent"], ["good", "silent"])
        silent = out["clips"][1]
        self.assertIn("very_short", silent["flags"])
        self.assertFalse(silent["recommended"])
        self.assertTrue(out["clips"][0]["recommended"])
        self.assertNotIn("very_short", out["clips"][0]["flags"])

    def test_mismatched_clips_and_names_are_refused_not_truncated(self):
        good = {"flags": [], "raw_seconds": 8.0, "peak": 0.5, "clip_ratio": 0.0, "speech_seconds": 8.0, "snr_db": 30.0}
        with mock.patch.object(srv, "_quick_clip_metrics", side_effect=lambda path: dict(good, flags=[])):
            with self.assertRaises(ValueError):
                srv._analyze_clips(["a", "b", "c"], ["a", "b"])
            with self.assertRaises(ValueError):
                srv._analyze_clips(["a"], ["a", "b"])


class FitContextTest(unittest.TestCase):
    def test_overlong_reference_is_refused_without_request_context(self):
        gen = _stub_generator()
        # 150 s of reference audio is 1875 frames: over the 2048 budget with any generation room.
        base = [Segment(speaker=0, text="reference", audio=torch.zeros(150 * SR))]
        with self.assertRaisesRegex(ValueError, "too long for the prompt"):
            srv._fit_context(base, [], "hello there", 0, 20_000, gen)

    def test_short_reference_passes_through(self):
        gen = _stub_generator()
        base = [Segment(speaker=0, text="reference", audio=torch.zeros(5 * SR))]
        self.assertEqual(srv._fit_context(base, [], "hello there", 0, 20_000, gen), base)


class CloneVoiceTest(_LocalStorageCase):
    def setUp(self):
        super().setUp()
        self.client = TestClient(srv.app)

    def _post(self, files=None, **data):
        files = files or [
            ("audio", ("a.wav", b"clip-a", "audio/wav")),
            ("audio", ("b.wav", b"clip-b", "audio/wav")),
        ]
        return self.client.post("/clone-voice", files=files, data={"companion_id": "alice", **data})

    def _stt(self, handler):
        """Point MISO_STT_URL at a stubbed STT engine; records each request it gets."""
        seen = []

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request, len(seen) - 1)

        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(srv, "STT_URL", "http://stt:8000"))
        stack.enter_context(mock.patch.object(srv, "_STT_TRANSPORT", httpx.MockTransport(record)))
        self.addCleanup(stack.close)
        return seen

    def _preprocess(self, *clips):
        """Each upload's bytes name the tensor its preprocessing returns; b"broken" fails."""

        def preprocess(path):
            with open(path, "rb") as f:
                raw = f.read()
            if raw == b"broken":
                raise RuntimeError("cannot decode")
            return clips[int(raw.decode().rsplit("-", 1)[1])], {"applied": [], "warnings": []}

        patcher = mock.patch.object(srv, "_preprocess_reference", preprocess)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_companion_id_that_is_not_a_plain_id_is_refused_and_writes_nothing(self):
        for bad in ("../media", "a/b", "voice_clones/../x", "..", "a.b", "x" * 65):
            resp = self._post(companion_id=bad)
            self.assertEqual(resp.status_code, 422, bad)
            self.assertIn("companion_id must match", resp.json()["error"])
        self.assertEqual(self.storage.list_keys(""), [])

    def test_transcript_and_clip_count_follow_the_stored_reference(self):
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), -0.5))
        texts = ["first clip says this.", "second clip says that."]
        seen = self._stt(lambda req, i: httpx.Response(200, json={"text": f" {texts[i]} ", "language": "en"}))
        r = self._post(
            files=[
                ("audio", ("bad.wav", b"broken", "audio/wav")),
                ("audio", ("a.wav", b"clip-0", "audio/wav")),
                ("audio", ("b.wav", b"clip-1", "audio/wav")),
            ],
            language="en-GB",
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["num_clips"], 2)  # bad.wav is not in the clone
        self.assertTrue(body["has_transcript"])
        self.assertEqual(body["reference_text_source"], "stt")
        self.assertEqual(body["reference_text_stt"], {"language": "en"})

        # One request per stored clip, in clip order, never the dropped upload.
        self.assertEqual(len(seen), 2)
        for req, level in zip(seen, (0.25, -0.5)):
            self.assertEqual(str(req.url), "http://stt:8000/transcribe")
            form = req.read()
            self.assertIn(b'name="language"\r\n\r\nen\r\n', form)
            self.assertIn(b'name="audio"; filename="clip', form)
            wav = form[form.index(b"RIFF") :]
            heard, rate = sf.read(io.BytesIO(wav[: wav.rindex(b"\r\n--")]), dtype="float32")
            self.assertEqual(rate, SR)
            self.assertEqual(len(heard), 3 * SR)
            np.testing.assert_allclose(heard, level, atol=1e-3)

        stored = srv._prompt_from_safetensors(self.storage.get("voice_clones/alice/prompt.safetensors"))
        self.assertEqual(stored["ref_audio"].shape[-1], 6 * SR)
        self.assertEqual(stored["ref_text"], "first clip says this. second clip says that.")
        meta = json.loads(self.storage.get("voice_clones/alice/meta.json"))
        self.assertEqual(meta["num_clips"], 2)
        self.assertEqual(meta["reference_text_source"], "stt")

    def test_stt_engine_and_model_are_recorded_when_returned(self):
        self._preprocess(torch.full((3 * SR,), 0.25))
        self._stt(lambda req, i: httpx.Response(200, json={"text": "hi", "engine": "whisper", "model": "large-v3"}))
        r = self._post(files=[("audio", ("a.wav", b"clip-0", "audio/wav"))])
        self.assertEqual(r.status_code, 200, r.text)
        meta = json.loads(self.storage.get("voice_clones/alice/meta.json"))
        self.assertEqual(meta["reference_text_stt"], {"language": "en", "engine": "whisper", "model": "large-v3"})

    def test_only_the_audio_kept_under_the_cap_is_transcribed(self):
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25))
        seen = self._stt(lambda req, i: httpx.Response(200, json={"text": f"clip {i}"}))
        # 3 + 3 + 3 s capped at 6.2 s: the third clip keeps 0.2 s, too little to transcribe.
        with mock.patch.object(srv, "REF_MAX_SECONDS", 6.2):
            r = self._post(
                files=[("audio", (f"{i}.wav", f"clip-{i}".encode(), "audio/wav")) for i in range(3)],
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(seen), 2)
        stored = srv._prompt_from_safetensors(self.storage.get("voice_clones/alice/prompt.safetensors"))
        self.assertEqual(stored["ref_text"], "clip 0 clip 1")

    def test_caller_transcript_skips_the_stt_engine(self):
        self._preprocess(torch.full((3 * SR,), 0.25))
        seen = self._stt(lambda req, i: httpx.Response(500))
        r = self._post(files=[("audio", ("a.wav", b"clip-0", "audio/wav"))], reference_text="my own words")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen, [])
        self.assertEqual(r.json()["reference_text_source"], "request")
        self.assertNotIn("reference_text_stt", r.json())

    def test_the_calling_consumer_is_the_clones_owner_on_create_and_import(self):
        # The clone routes record the named consumer (ECHO_CLONE_TOKENS) that made or imported the clone.
        tokens = "argus-mask:mask-token-0123456789abcdef,agent-composer:composer-token-0123456789abcdef"
        self._preprocess(torch.full((3 * SR,), 0.25))
        self._stt(lambda req, i: httpx.Response(500))
        with mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": tokens}):
            mask = {"Authorization": "Bearer mask-token-0123456789abcdef"}
            r = self.client.post(
                "/clone-voice",
                files=[("audio", ("a.wav", b"clip-0", "audio/wav"))],
                data={"companion_id": "alice", "reference_text": "my own words"},
                headers=mask,
            )
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["owner"], "argus-mask")
            meta = json.loads(self.storage.get("voice_clones/alice/meta.json"))
            self.assertEqual(meta["owner"], "argus-mask")
            archive = _archive({"ref_audio": torch.zeros(SR)}, {**meta, "owner": "someone-else"})
            composer = {"Authorization": "Bearer composer-token-0123456789abcdef"}
            r = self.client.post(
                "/clones/import",
                files={"archive": ("a.zip", archive, "application/zip")},
                data={"companion_id": "alice-copy"},
                headers=composer,
            )
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(json.loads(self.storage.get("voice_clones/alice-copy/meta.json"))["owner"], "agent-composer")

    def test_clips_the_cap_cuts_out_are_not_counted(self):
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25))
        with mock.patch.object(srv, "STT_URL", ""), mock.patch.object(srv, "REF_MAX_SECONDS", 5.0):
            r = self._post(files=[("audio", (f"{i}.wav", f"clip-{i}".encode(), "audio/wav")) for i in range(3)])
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["num_clips"], 2)
        self.assertEqual(json.loads(self.storage.get("voice_clones/alice/meta.json"))["num_clips"], 2)

    def test_caller_transcript_of_a_dropped_clip_is_refused_without_stt(self):
        self._preprocess(torch.full((3 * SR,), 0.25))
        files = [("audio", ("bad.wav", b"broken", "audio/wav")), ("audio", ("a.wav", b"clip-0", "audio/wav"))]
        with mock.patch.object(srv, "STT_URL", ""):
            r = self._post(files=files, reference_text="words from both clips")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("failed preprocessing", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_caller_transcript_of_a_capped_reference_is_refused_without_stt(self):
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25))
        files = [("audio", (f"{i}.wav", f"clip-{i}".encode(), "audio/wav")) for i in range(2)]
        with mock.patch.object(srv, "STT_URL", ""), mock.patch.object(srv, "REF_MAX_SECONDS", 4.0):
            r = self._post(files=files, reference_text="all six seconds")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("MISO_REF_MAX_SECONDS", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_caller_transcript_that_no_longer_matches_is_replaced_by_stt(self):
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25))
        seen = self._stt(lambda req, i: httpx.Response(200, json={"text": f"clip {i}"}))
        files = [("audio", (f"{i}.wav", f"clip-{i}".encode(), "audio/wav")) for i in range(2)]
        with mock.patch.object(srv, "REF_MAX_SECONDS", 4.0):
            r = self._post(files=files, reference_text="all six seconds")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(seen), 2)
        self.assertEqual(r.json()["reference_text_source"], "stt")
        self.assertIn("MISO_REF_MAX_SECONDS", r.json()["reference_text_discarded"])
        stored = srv._prompt_from_safetensors(self.storage.get("voice_clones/alice/prompt.safetensors"))
        self.assertEqual(stored["ref_text"], "clip 0 clip 1")

    def test_without_stt_url_the_clone_has_no_transcript(self):
        self._preprocess(torch.full((3 * SR,), 0.25))
        with mock.patch.object(srv, "STT_URL", ""):
            r = self._post(files=[("audio", ("a.wav", b"clip-0", "audio/wav"))])
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(r.json()["has_transcript"])
        self.assertIsNone(r.json()["reference_text_source"])

    def test_stt_request_sends_only_its_own_token_with_plain_http_guard(self):
        self._preprocess(torch.full((3 * SR,), 0.25))
        seen = self._stt(lambda req, i: httpx.Response(200, json={"text": "hello"}))
        files = [("audio", ("a.wav", b"clip-0", "audio/wav"))]
        token = "caller-token-0123456789abcdef"
        override = "stt-override-0123456789abcdef"
        own = {"ECHO_API_TOKEN": token, "MISO_STT_TOKEN": override}

        # Plain http to an unlisted host withholds the token.
        with (
            mock.patch.object(srv, "STT_URL", "http://stt:8000"),
            mock.patch.object(srv, "_stt_token_refusal_logged", False),
            mock.patch.dict(os.environ, {**own, "ARGUS_PLAIN_HTTP_KEY_HOSTS": ""}, clear=False),
        ):
            r = self._post(files=files)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(seen[-1].headers.get("authorization"))

        # Allowing the host in ARGUS_PLAIN_HTTP_KEY_HOSTS sends MISO_STT_TOKEN.
        with (
            mock.patch.object(srv, "STT_URL", "http://stt:8000"),
            mock.patch.dict(os.environ, {**own, "ARGUS_PLAIN_HTTP_KEY_HOSTS": "stt:8000"}, clear=False),
        ):
            r = self._post(files=files)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen[-1].headers.get("authorization"), f"Bearer {override}")

        # HTTPS sends the token without an allowlist.
        with (
            mock.patch.object(srv, "STT_URL", "https://stt.test"),
            mock.patch.dict(
                os.environ,
                {**own, "ARGUS_PLAIN_HTTP_KEY_HOSTS": ""},
                clear=False,
            ),
        ):
            r = self._post(files=files)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen[-1].headers.get("authorization"), f"Bearer {override}")

    def test_stt_request_never_sends_the_caller_token(self):
        """ARGUS_ECHO_API_TOKEN opens echo's own writes: the STT engine, on whatever host, must not get it."""
        self._preprocess(torch.full((3 * SR,), 0.25))
        seen = self._stt(lambda req, i: httpx.Response(200, json={"text": "hello"}))
        files = [("audio", ("a.wav", b"clip-0", "audio/wav"))]
        env = {
            "ARGUS_ECHO_API_TOKEN": "caller-token-0123456789abcdef",
            "ARGUS_ECHO_MISO_STT_TOKEN": "",
            "MISO_STT_TOKEN": "",
            "ARGUS_PLAIN_HTTP_KEY_HOSTS": "stt:8000",
        }
        for url in ("https://stt.test", "http://stt:8000", "http://127.0.0.1:8031"):
            with self.subTest(url), mock.patch.object(srv, "STT_URL", url), mock.patch.dict(os.environ, env):
                r = self._post(files=files)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertNotIn("authorization", seen[-1].headers)
        self.assertEqual(len(seen), 3)

    def test_stt_failures_refuse_the_clone(self):
        def timeout(req, i):
            raise httpx.ReadTimeout("slow", request=req)

        def refused(req, i):
            raise httpx.ConnectError("connection refused", request=req)

        cases = {
            "busy": (lambda req, i: httpx.Response(503, json={"error": "busy"}, headers={"Retry-After": "7"}), 503, "7"),
            "unreachable": (refused, 503, "5"),
            "timeout": (timeout, 504, None),
            "server error": (lambda req, i: httpx.Response(500, text="boom"), 502, None),
            "bad language": (lambda req, i: httpx.Response(422, json={"error": "Unknown language"}), 502, None),
            "not json": (lambda req, i: httpx.Response(200, text="<html>"), 502, None),
            "no text": (lambda req, i: httpx.Response(200, json={"segments": []}), 502, None),
            "all empty": (lambda req, i: httpx.Response(200, json={"text": "  "}), 502, None),
            "second clip fails": (
                lambda req, i: httpx.Response(200, json={"text": "ok"}) if i == 0 else httpx.Response(500),
                502,
                None,
            ),
        }
        self._preprocess(torch.full((3 * SR,), 0.25), torch.full((3 * SR,), 0.25))
        for name, (handler, status, retry_after) in cases.items():
            with self.subTest(name):
                stack = contextlib.ExitStack()
                with stack:
                    stack.enter_context(mock.patch.object(srv, "STT_URL", "http://stt:8000"))
                    stack.enter_context(
                        mock.patch.object(
                            srv, "_STT_TRANSPORT", httpx.MockTransport(_counting(handler))
                        )
                    )
                    r = self._post(
                        files=[("audio", (f"{i}.wav", f"clip-{i}".encode(), "audio/wav")) for i in range(2)],
                        companion_id=f"x-{name.replace(' ', '-')}",
                    )
                self.assertEqual(r.status_code, status, r.text)
                self.assertIn("Speech-to-text", r.json()["error"])
                self.assertEqual(r.headers.get("Retry-After"), retry_after)
        # A refused clone stores nothing.
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])


def _counting(handler):
    calls = []

    def wrapped(request):
        calls.append(request)
        return handler(request, len(calls) - 1)

    return wrapped


class ImportCloneTest(_LocalStorageCase):
    def test_a_float_clip_count_is_kept(self):
        out = srv._import_clone(_archive({"ref_audio": torch.zeros(SR)}, {"num_clips": 5.0}), "", "Voice", replace=True)
        self.assertEqual((out["num_clips"], type(out["num_clips"])), (5, int))

    def test_non_object_meta_is_ignored(self):
        for meta in ("[1, 2]", '"text"', "7", "null"):
            out = srv._import_clone(_archive({"ref_audio": torch.zeros(SR)}, meta), "", "Voice", replace=True)
            self.assertEqual(out["companion_id"], "voice", meta)

    def test_deeply_nested_meta_is_ignored(self):
        for nested in ("[" * 100_000, '{"a":' * 100_000):
            out = srv._import_clone(_archive({"ref_audio": torch.zeros(SR)}, nested), "", "Voice", replace=True)
            self.assertEqual(out["companion_id"], "voice")

    def test_deeply_nested_prompt_header_is_a_validation_error(self):
        header = b"[" * 100_000
        with self.assertRaisesRegex(ValueError, "malformed header"):
            srv.safetensors_metadata(len(header).to_bytes(8, "little") + header)

    def test_non_string_meta_ids_are_ignored(self):
        out = srv._import_clone(_archive({"ref_audio": torch.zeros(SR)}, {"companion_id": 7, "name": ["x"]}), "", "")
        self.assertEqual(out["companion_id"], "imported-voice")

    def test_malformed_prompt_fields_are_validation_errors(self):
        for prompt in (
            {"ref_audio": torch.zeros(SR), "speaker": None},
            {"ref_audio": torch.zeros(SR), "speaker": [1]},
            {"ref_audio": torch.zeros(SR), "speaker": "1.5"},
            {"ref_audio": torch.zeros(SR), "sample_rate": "fast"},
            {"ref_audio": torch.zeros(SR), "sample_rate": 0},
            {"ref_audio": torch.zeros(SR), "sample_rate": -24000},
            {"ref_audio": torch.tensor(0.5)},
            {"ref_audio": torch.zeros(0)},
            {"not_ref_audio": torch.zeros(SR)},
        ):
            with self.assertRaises(ValueError, msg=str(prompt)):
                srv._import_clone(_archive(prompt), "bob", "")
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_non_finite_reference_audio_is_refused(self):
        client = TestClient(srv.app)
        for bad in (float("nan"), float("inf"), float("-inf"), 1e300):  # 1e300 is finite until the cast to float32
            samples = torch.zeros(SR, dtype=torch.float64)
            samples[SR // 2] = bad
            files = {"archive": ("v.zip", _archive({"ref_audio": samples}), "application/zip")}
            r = client.post("/clones/import", files=files, data={"companion_id": "bob"})
            self.assertEqual(r.status_code, 422, (bad, r.text))
            self.assertIn("NaN or infinite", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_sidecar_numbers_are_validated_and_duration_comes_from_the_prompt(self):
        for bad in ({"total_seconds": "x", "num_clips": "3"}, {"total_seconds": None, "num_clips": True},
                    {"total_seconds": {"a": 1}, "num_clips": -2}, {"total_seconds": 999.0, "num_clips": 2.5}):
            out = srv._import_clone(_archive({"ref_audio": torch.zeros(2 * SR)}, bad), "bob", "", replace=True)
            stored = json.loads(self.storage.get("voice_clones/bob/meta.json"))
            for meta in (out, stored):
                self.assertEqual((meta["total_seconds"], meta["num_clips"]), (2.0, 0), bad)
            self.assertEqual(out["duration"], 2.0)
        out = srv._import_clone(_archive({"ref_audio": torch.zeros(SR)}, {"num_clips": 3}), "bob", "", replace=True)
        self.assertEqual(out["num_clips"], 3)

    def test_fallback_duration_uses_the_clones_sample_rate(self):
        out = srv._import_clone(_archive({"ref_audio": torch.zeros(32000), "sample_rate": 16000}), "bob", "")
        self.assertEqual(out["total_seconds"], 2.0)

    def test_existing_clone_is_not_replaced_without_replace(self):
        first = srv._import_clone(_archive({"ref_audio": torch.ones(SR)}, {"companion_id": "alice", "name": "A"}), "", "")
        self.assertEqual(first["companion_id"], "alice")
        other = _archive({"ref_audio": torch.zeros(2 * SR)}, {"companion_id": "alice", "name": "Other"})
        for override in ("", "alice"):  # the id from the archive, or named by the caller
            with self.assertRaises(srv.CloneExistsError):
                srv._import_clone(other, override, "")
        kept = srv._prompt_from_safetensors(self.storage.get("voice_clones/alice/prompt.safetensors"))
        self.assertEqual(kept["ref_audio"].shape[-1], SR)
        self.assertEqual(json.loads(self.storage.get("voice_clones/alice/meta.json"))["name"], "A")

        replaced = srv._import_clone(other, "", "", replace=True)
        self.assertEqual(replaced["companion_id"], "alice")
        kept = srv._prompt_from_safetensors(self.storage.get("voice_clones/alice/prompt.safetensors"))
        self.assertEqual(kept["ref_audio"].shape[-1], 2 * SR)

    def test_import_route_answers_409_then_takes_replace(self):
        client = TestClient(srv.app)
        archive = _archive({"ref_audio": torch.ones(SR)}, {"companion_id": "alice"})
        files = {"archive": ("v.zip", archive, "application/zip")}
        self.assertEqual(client.post("/clones/import", files=files).status_code, 200)
        r = client.post("/clones/import", files=files)
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("replace=true", r.json()["error"])
        self.assertEqual(client.post("/clones/import", files=files, data={"replace": "true"}).status_code, 200)


class _Boom:
    """A pickle payload that runs a command when unpickled."""

    def __reduce__(self):
        return (os.system, ("echo pwned",))


def _no_unpickling():
    """Spy every way the import path could unpickle; tests assert none is called."""
    stack = contextlib.ExitStack()
    spies = {
        name: stack.enter_context(mock.patch(name, wraps=target))
        for name, target in (("torch.load", torch.load), ("pickle.load", pickle.load), ("pickle.loads", pickle.loads))
    }
    spies["os.system"] = stack.enter_context(mock.patch("os.system"))
    return stack, spies


def _safetensors_raw(header, body: bytes = b"") -> bytes:
    """A hand-built safetensors file: 8-byte little-endian header length, header, data."""
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + body


class CloneArchiveSafetyTest(_LocalStorageCase):
    """Clone archives carry prompt.safetensors; uploaded bytes never reach an unpickler."""

    def setUp(self):
        super().setUp()
        self.client = TestClient(srv.app)

    def _import(self, archive: bytes, **data):
        return self.client.post("/clones/import", files={"archive": ("v.zip", archive, "application/zip")}, data=data)

    def _unzip(self, data: bytes) -> dict:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return {n: zf.read(n) for n in zf.namelist()}

    def test_import_round_trips_through_download(self):
        from safetensors import safe_open
        from safetensors.torch import load

        audio = torch.linspace(-0.5, 0.5, 32000)
        archive = _archive(
            {"ref_audio": audio, "speaker": 1, "sample_rate": 16000, "ref_text": "héllo there"},
            {"companion_id": "alice", "name": "Alice", "temperature": 0.7},
        )
        stack, spies = _no_unpickling()
        with stack:
            r = self._import(archive)
        self.assertEqual(r.status_code, 200, r.text)
        for name, spy in spies.items():
            self.assertFalse(spy.called, name)
        self.assertEqual(r.json()["total_seconds"], 2.0)

        r = self.client.get("/clones/alice/download")
        self.assertEqual(r.status_code, 200, r.text)
        members = self._unzip(r.content)
        self.assertEqual(sorted(members), ["meta.json", "prompt.safetensors"])
        tensors = load(members["prompt.safetensors"])
        self.assertEqual(sorted(tensors), ["ref_audio"])
        torch.testing.assert_close(tensors["ref_audio"], audio)
        path = os.path.join(self.tmp.name, "check.safetensors")
        with open(path, "wb") as f:
            f.write(members["prompt.safetensors"])
        with safe_open(path, framework="pt") as f:
            metadata = f.metadata()
        self.assertEqual(metadata["speaker"], "1")
        self.assertEqual(metadata["sample_rate"], "16000")
        self.assertEqual(metadata["ref_text"], "héllo there")
        self.assertEqual(metadata["format"], "miso-clone")
        self.assertEqual(json.loads(members["meta.json"])["temperature"], 0.7)

        # The downloaded archive imports again, unchanged.
        r = self._import(r.content, companion_id="alice2")
        self.assertEqual(r.status_code, 200, r.text)
        srv._clone_cache.clear()
        again = srv._load_clone("alice2")
        torch.testing.assert_close(again["ref_audio"], audio)
        self.assertEqual((again["speaker"], again["sample_rate"], again["ref_text"]), (1, 16000, "héllo there"))
        self.assertEqual(json.loads(self.storage.get("voice_clones/alice2/meta.json"))["temperature"], 0.7)

    def test_prompt_to_safetensors_refuses_a_fractional_speaker_or_sample_rate(self):
        prompt = {
            "ref_audio": torch.zeros(8),
            "speaker": 3.7,
            "sample_rate": SR,
            "ref_text": "hi",
        }
        with self.assertRaises(ValueError):
            srv._prompt_to_safetensors(prompt)
        prompt["speaker"] = 1
        prompt["sample_rate"] = 16000.5
        with self.assertRaises(ValueError):
            srv._prompt_to_safetensors(prompt)

    def test_prompt_to_safetensors_handles_shared_storage_tensors(self):
        base = torch.arange(16, dtype=torch.float32)
        prompt = {
            "ref_audio": base[:8],
            "extra_view": base[4:12],
            "speaker": 0,
            "sample_rate": SR,
            "ref_text": "hi",
        }
        blob = srv._prompt_to_safetensors(prompt)
        self.assertGreater(len(blob), 8)

    def test_legacy_prompt_pt_archive_is_refused_unread(self):
        pt = io.BytesIO()
        torch.save({"ref_audio": torch.zeros(SR), "ref_text": "hi", "speaker": 0}, pt)
        stack, spies = _no_unpickling()
        with stack:
            r = self._import(_legacy_archive(pt.getvalue(), {"companion_id": "alice"}))
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("Re-export", r.json()["error"])
        self.assertIn("prompt.safetensors", r.json()["error"])
        for name, spy in spies.items():
            self.assertFalse(spy.called, name)
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_malicious_pickle_is_never_unpickled(self):
        evil = pickle.dumps({"ref_audio": _Boom()})  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it is never loaded
        for archive in (
            _legacy_archive(evil),  # where an old archive kept its prompt
            _zip({"prompt.safetensors": evil}),  # or disguised as the new format
        ):
            stack, spies = _no_unpickling()
            with stack:
                r = self._import(archive)
            self.assertEqual(r.status_code, 422, r.text)
            for name, spy in spies.items():
                self.assertFalse(spy.called, name)
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_safetensors_wins_over_a_bundled_prompt_pt(self):
        from safetensors.torch import save

        members = {
            "prompt.safetensors": save({"ref_audio": torch.ones(SR)}),
            "prompt.pt": pickle.dumps({"ref_audio": _Boom()}),  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it is never loaded
        }
        stack, spies = _no_unpickling()
        with stack:
            r = self._import(_zip(members), companion_id="bob")
        self.assertEqual(r.status_code, 200, r.text)
        for name, spy in spies.items():
            self.assertFalse(spy.called, name)

    def test_another_engines_archive_is_422_and_stores_nothing(self):
        # Field checks already refuse an XTTS or Qwen prompt (no ref_audio). A Miso-shaped prompt whose
        # metadata or sidecar names another engine used to import; it must be refused the same way.
        prompt = {"ref_audio": torch.zeros(SR), "engine": "xtts"}
        r = self._import(_archive(prompt), companion_id="bob")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("'xtts' clone", r.json()["error"])
        r = self._import(_archive({"ref_audio": torch.zeros(SR)}, {"companion_id": "bob", "engine": "qwen-tts"}))
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("qwen-tts", r.json()["error"])
        r = self._import(
            _archive({"ref_audio": torch.zeros(SR), "engine": "miso"}, {"engine": "miso"}), companion_id="bob"
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            sorted(self.storage.list_keys("voice_clones/")),
            ["voice_clones/bob/meta.json", "voice_clones/bob/prompt.safetensors"],
        )

    def test_malformed_safetensors_are_422(self):
        good_header = {"ref_audio": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
        cases = {
            "garbage": b"not a safetensors file at all",
            "truncated": b"\x05\x00",
            "header past the end": (10**6).to_bytes(8, "little") + b"{}",
            "header not json": _safetensors_raw(b"{nope", b""),
            "header not an object": _safetensors_raw([1, 2]),
            "non-string metadata": _safetensors_raw({**good_header, "__metadata__": {"speaker": 1}}, b"\0" * 16),
            "metadata not a map": _safetensors_raw({**good_header, "__metadata__": ["x"]}, b"\0" * 16),
            "tensor data short": _safetensors_raw(good_header, b"\0" * 8),
            "offsets past the data": _safetensors_raw(
                {"ref_audio": {"dtype": "F32", "shape": [4], "data_offsets": [0, 1 << 40]}}, b"\0" * 16
            ),
            "unknown dtype": _safetensors_raw(
                {"ref_audio": {"dtype": "NOPE", "shape": [4], "data_offsets": [0, 16]}}, b"\0" * 16
            ),
            "no ref_audio": _safetensors_raw({"other": good_header["ref_audio"]}, b"\0" * 16),
        }
        for label, blob in cases.items():
            r = self._import(_zip({"prompt.safetensors": blob}), companion_id="bob")
            self.assertEqual(r.status_code, 422, f"{label}: {r.text}")
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_unreadable_members_are_422(self):
        def patched(member: str, offset: int, size: int, change) -> bytes:
            """The archive with one field of ``member``'s central directory entry passed through ``change``."""
            data = bytearray(_archive({"ref_audio": torch.zeros(SR)}, {"name": "x"}))
            at = data.find(b"PK\x01\x02")
            while data[at + 46 : at + 46 + len(member)] != member.encode():
                at = data.find(b"PK\x01\x02", at + 4)
            field = slice(at + offset, at + offset + size)
            data[field] = change(int.from_bytes(data[field], "little")).to_bytes(size, "little")
            return bytes(data)

        for member in ("prompt.safetensors", "meta.json"):
            cases = {
                f"cannot read {member}": (
                    patched(member, 16, 4, lambda crc: crc ^ 1),  # a bad CRC
                    patched(member, 8, 2, lambda flags: flags | 0x1),  # encrypted
                ),
                f"{member} uses an unsupported zip compression method": (patched(member, 10, 2, lambda _method: 99),),
            }
            for error, archive in ((error, a) for error, archives in cases.items() for a in archives):
                with self.subTest(error=error):
                    r = self._import(archive, companion_id="bob")
                    self.assertEqual(r.status_code, 422, r.text)
                    self.assertIn(error, r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_oversized_members_are_refused(self):
        archive = _archive({"ref_audio": torch.zeros(SR)})
        with mock.patch.object(srv, "_MAX_PROMPT_BYTES", 1024):
            r = self._import(archive)
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("prompt.safetensors is larger than 1024 bytes", r.json()["error"])
        with mock.patch.object(srv, "_MAX_META_BYTES", 8):
            r = self._import(_archive({"ref_audio": torch.zeros(SR)}, {"name": "much too long"}))
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("meta.json is larger than 8 bytes", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_download_of_a_missing_clone_is_404(self):
        self.assertEqual(self.client.get("/clones/ghost/download").status_code, 404)

    def test_download_500_does_not_echo_the_exception(self):
        archive = _archive({"ref_audio": torch.ones(SR), "ref_text": "hi", "speaker": 0}, {"companion_id": "alice"})
        self.assertEqual(self._import(archive).status_code, 200)

        def boom(_prompt):
            raise RuntimeError("/data/voice_clones/alice/prompt.pt is unreadable")

        with mock.patch.object(srv, "_prompt_to_safetensors", boom):
            r = self.client.get("/clones/alice/download")
        self.assertEqual(r.status_code, 500, r.text)
        body = r.json()
        self.assertEqual(body["error"], "Failed to bundle clone")
        self.assertNotIn("/data/voice_clones", r.text)
        self.assertTrue(body.get("request_id"))

    def test_import_500_does_not_echo_the_exception(self):
        archive = _archive({"ref_audio": torch.ones(SR), "ref_text": "hi", "speaker": 0}, {"companion_id": "alice"})

        def boom(*_args, **_kwargs):
            raise OSError("/data/voice_clones/alice/prompt.safetensors: permission denied")

        with mock.patch.object(srv, "_import_clone", boom):
            r = self._import(archive)
        self.assertEqual(r.status_code, 500, r.text)
        body = r.json()
        self.assertEqual(body["error"], "Failed to import voice")
        self.assertNotIn("/data/voice_clones", r.text)
        self.assertTrue(body.get("request_id"))

    def test_non_floating_ref_audio_is_rejected(self):
        """Integer and bool waveforms have no agreed scale; only floating-point ref_audio is imported."""
        from safetensors.torch import save

        rejected = (
            torch.tensor([0, 1, -2], dtype=torch.int16),
            torch.tensor([0, 1, 255], dtype=torch.uint8),
            torch.tensor([False, True, False]),
        )
        for audio in rejected:
            blob = save({"ref_audio": audio})
            with self.assertRaisesRegex(ValueError, "floating-point"):
                srv._prompt_from_safetensors(blob)
            r = self._import(_zip({"prompt.safetensors": blob}), companion_id="bob")
            self.assertEqual(r.status_code, 422, f"{audio.dtype}: {r.text}")
            self.assertIn("floating-point", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

        # A complex tensor cannot be written by safetensors; the same check still refuses one.
        real = save({"ref_audio": torch.zeros(4)})
        with mock.patch("safetensors.torch.load", return_value={"ref_audio": torch.zeros(4, dtype=torch.complex64)}):
            with self.assertRaisesRegex(ValueError, "floating-point"):
                srv._prompt_from_safetensors(real)

        for dtype, companion in ((torch.float32, "ok-f32"), (torch.float16, "ok-f16")):
            audio = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=dtype)
            blob = save({"ref_audio": audio})
            prompt = srv._prompt_from_safetensors(blob)
            self.assertEqual(prompt["ref_audio"].dtype, torch.float32)
            torch.testing.assert_close(prompt["ref_audio"], audio.to(torch.float32))
            r = self._import(_zip({"prompt.safetensors": blob}), companion_id=companion)
            self.assertEqual(r.status_code, 200, f"{dtype}: {r.text}")


class ListClonesTest(_LocalStorageCase):
    def test_malformed_sidecars_do_not_break_the_listing(self):
        self.storage.put("voice_clones/a/meta.json", json.dumps({"companion_id": "a", "created_at": 5}).encode())
        self.storage.put("voice_clones/b/meta.json", b"[1, 2]")
        self.storage.put("voice_clones/c/meta.json", json.dumps({"companion_id": "c", "created_at": "2026"}).encode())
        self.storage.put("voice_clones/d/meta.json", json.dumps({"companion_id": "d", "created_at": 9}).encode())
        self.assertEqual([c["companion_id"] for c in srv._list_clones()], ["d", "a", "c"])


class SttPeerTest(unittest.TestCase):
    """Where Miso finds the speech-to-text engine: its own variables only. The suite-wide ARGUS_WHISPER_URL
    is not an opt-in. The suite file is off in tests (conftest.py), so only these variables are read."""

    NAMES = ("ARGUS_ECHO_MISO_STT_URL", "MISO_STT_URL", "MISO_WHISPER_URL", "ARGUS_WHISPER_URL")

    def _resolve(self, **env: str) -> str:
        with mock.patch.dict(os.environ, {**dict.fromkeys(self.NAMES, ""), **env}):
            return srv._stt_url()

    def test_own_variable_then_the_old_name_not_the_suite_wide_one(self):
        every = {"MISO_STT_URL": "http://own:1/", "MISO_WHISPER_URL": "http://old:2", "ARGUS_WHISPER_URL": "http://suite:3"}
        self.assertEqual(self._resolve(**every), "http://own:1")  # no trailing slash
        self.assertEqual(self._resolve(**{**every, "MISO_STT_URL": ""}), "http://old:2")
        self.assertEqual(self._resolve(ARGUS_WHISPER_URL="http://suite:3"), "")

    def test_empty_miso_stt_url_does_not_send_clips_to_the_suite_whisper(self):
        self.assertEqual(self._resolve(ARGUS_WHISPER_URL="http://whisper:8031"), "")
        self.assertEqual(self._resolve(MISO_STT_URL="", ARGUS_WHISPER_URL="http://whisper:8031"), "")
        self.assertEqual(self._resolve(MISO_STT_URL="   ", ARGUS_WHISPER_URL="http://whisper:8031"), "")
        self.assertEqual(
            self._resolve(MISO_STT_URL="off", MISO_WHISPER_URL="http://old:2", ARGUS_WHISPER_URL="http://suite:3"),
            "",
        )

    def test_unset_or_off_is_no_transcription(self):
        self.assertEqual(self._resolve(), "")
        self.assertEqual(self._resolve(MISO_STT_URL="off", ARGUS_WHISPER_URL="http://suite:3"), "")

    def test_a_malformed_url_is_refused_not_read_as_unset(self):
        with self.assertRaises(PeerRefused) as raised:
            self._resolve(MISO_STT_URL="whisper:8031")
        self.assertNotIn("whisper:8031", str(raised.exception))  # the variable is named, never the value


if __name__ == "__main__":
    unittest.main()
