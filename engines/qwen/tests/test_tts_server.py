"""TTSModelManager lease / keep-alive and /clone-voice validation tests.

No torch, qwen_tts or S3 needed: torch is stubbed and S3 helpers are patched.
Needs fastapi, python-multipart, httpx and structlog.
Run from engines/qwen/: uv run --no-project --python 3.13 --with-requirements requirements-test.txt python -m pytest -q tests
"""

import asyncio
import contextlib
import json
import os
import sys
import types
import unittest
import weakref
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
from argus_cortex import ModelState  # noqa: E402
from tts_server import TTSModelManager  # noqa: E402


def _wav(seconds: float = 4.0, sr: int = 24000) -> bytes:
    """A real WAV clip: /clone-voice decodes the upload before it takes the per-id lock."""
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype="float32"), sr, format="WAV")
    return buf.getvalue()


class FakeInner:
    def __init__(self):
        self.device = "cuda:0"
        self.moves = []

    def to(self, device):
        self.moves.append(device)
        self.device = device
        return self


class FakeWrapper:
    def __init__(self):
        self.model = FakeInner()
        self.device = "cuda:0"


def _manager(gpu: float, cpu: float, managers: list | None = None) -> TTSModelManager:
    mgr = TTSModelManager()
    mgr.keep_alive_gpu = gpu
    mgr.keep_alive_cpu = cpu
    mgr._base_model = FakeWrapper()
    mgr._custom_model = FakeWrapper()
    mgr._state = ModelState.GPU
    if managers is not None:
        managers.append(mgr)
    return mgr


async def _spin(seconds: float = 0.05) -> None:
    await asyncio.sleep(seconds)


class _IdleClock:
    """Fake timing for the manager's idle stages: its keep-alive waits never elapse by themselves.

    ``_eviction_loop`` sleeps on ``asyncio.sleep`` for its GPU and CPU keep-alive stages, so
    replacing that sleep makes ``release`` the only way a stage ends: the state asserted before
    each release cannot be raced by a wall-clock slip.
    """

    def __init__(self):
        self._gated = []  # managers whose keep-alive waits are held
        self._parked = {}  # manager -> the future its eviction loop is waiting on
        self._real_sleep = tts_server.asyncio.sleep

    def install(self, case: "unittest.IsolatedAsyncioTestCase", mgr: TTSModelManager) -> None:
        """Gate *mgr*'s keep-alive waits; undone by the case's cleanups."""
        self._gated.append(mgr)
        patcher = mock.patch.object(tts_server.asyncio, "sleep", new=self._sleep)
        patcher.start()
        case.addCleanup(patcher.stop)

    def _sleep(self, delay, result=None):
        current = asyncio.current_task()
        for mgr in self._gated:
            if mgr._evict_task is current:
                wait = asyncio.get_running_loop().create_future()
                self._parked[mgr] = wait
                return wait
        return self._real_sleep(delay, result=result)

    async def release(self, mgr: TTSModelManager, *conditions) -> None:
        """Let *mgr* past one keep-alive stage, then wait for *conditions* to hold."""
        await _until(lambda: mgr in self._parked and not self._parked[mgr].done())
        self._parked.pop(mgr).set_result(None)
        await _until(lambda: all(c() for c in conditions))


def _blocking_load(mgr: TTSModelManager, fail: bool = False):
    """Replace ``mgr._load`` with one that blocks its worker thread until released."""
    import threading

    started, release = threading.Event(), threading.Event()

    def load(device):
        started.set()
        release.wait(5)
        if fail:
            raise RuntimeError("boom")
        mgr._base_model = FakeWrapper()
        mgr._custom_model = FakeWrapper()

    mgr._load = load
    return started, release


async def _until(cond, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


class _AsyncManagerTests(unittest.IsolatedAsyncioTestCase):
    """Cancels the eviction timers of every manager a test built, so they can't outlive it."""

    managers: list

    def setUp(self):
        self.managers = []

    async def asyncTearDown(self):
        tasks = [m._evict_task for m in self.managers if m._evict_task is not None and not m._evict_task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class LoadCancelTests(_AsyncManagerTests):
    """A caller cancelled during the first load must not strand the manager in LOADING."""

    async def _cancel_mid_load(self, mgr, started):
        async def gen():
            async with mgr.use():
                pass

        t = asyncio.create_task(gen())
        await _until(started.is_set)
        self.assertEqual(mgr.state, ModelState.LOADING)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.assertEqual(mgr._in_use, 0)
        self.assertFalse(mgr._lock.locked())

    async def test_cancelled_first_load_still_reaches_gpu_and_idle_timer(self):
        mgr = TTSModelManager()
        mgr.keep_alive_gpu, mgr.keep_alive_cpu = 0.05, 0
        started, release = _blocking_load(mgr)
        await self._cancel_mid_load(mgr, started)

        release.set()
        await _until(lambda: mgr.state == ModelState.GPU)
        self.assertTrue(mgr.is_ready)
        # Nobody is left to arm eviction: the load did, so the models leave the GPU.
        await _until(lambda: mgr.state == ModelState.UNLOADED)

    async def test_request_during_orphaned_load_waits_for_it(self):
        mgr = TTSModelManager()
        mgr.keep_alive_gpu, mgr.keep_alive_cpu = -1, -1
        started, release = _blocking_load(mgr)
        await self._cancel_mid_load(mgr, started)

        async def gen():
            async with mgr.use():
                return mgr.base_model, mgr.state

        t = asyncio.create_task(gen())
        await _spin()
        self.assertFalse(t.done())  # no lease handed out while still loading
        release.set()
        model, state = await asyncio.wait_for(t, 2)
        self.assertIsNotNone(model)
        self.assertEqual(state, ModelState.GPU)

    async def test_unload_during_orphaned_load_waits_then_frees(self):
        mgr = TTSModelManager()
        mgr.keep_alive_gpu, mgr.keep_alive_cpu = -1, -1
        started, release = _blocking_load(mgr)
        await self._cancel_mid_load(mgr, started)

        u = asyncio.create_task(mgr.unload())
        await _spin()
        self.assertFalse(u.done())
        release.set()
        await asyncio.wait_for(u, 2)
        self.assertEqual(mgr.state, ModelState.UNLOADED)
        self.assertIsNone(mgr.base_model)

    async def test_cancelled_load_that_fails_lands_in_error_and_retries(self):
        mgr = TTSModelManager()
        started, release = _blocking_load(mgr, fail=True)
        await self._cancel_mid_load(mgr, started)
        release.set()
        await _until(lambda: mgr.state == ModelState.ERROR)
        self.assertEqual(mgr._error, "boom")

        started, release = _blocking_load(mgr)
        release.set()
        async with mgr.use():
            self.assertEqual(mgr.state, ModelState.GPU)


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class LeaseTests(_AsyncManagerTests):
    async def test_immediate_keep_alive_does_not_demote_mid_generation(self):
        mgr = _manager(gpu=0, cpu=0, managers=self.managers)
        base = mgr.base_model
        async with mgr.use():
            await _spin()
            self.assertEqual(mgr.state, ModelState.GPU)
            self.assertIs(mgr.base_model, base)
            self.assertEqual(base.model.moves, [])
        await _spin()
        self.assertEqual(mgr.state, ModelState.UNLOADED)
        self.assertEqual([str(d) for d in base.model.moves], ["cpu"])

    async def test_unload_and_demote_wait_for_generation(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        async with mgr.use():
            demote = asyncio.create_task(mgr.demote_to_cpu())
            await _spin()
            self.assertFalse(demote.done())
            self.assertEqual(mgr.state, ModelState.GPU)
        await asyncio.wait_for(demote, 1)
        self.assertEqual(mgr.state, ModelState.CPU)

        mgr._state = ModelState.GPU
        async with mgr.use():
            unload = asyncio.create_task(mgr.unload())
            await _spin()
            self.assertFalse(unload.done())
            self.assertIsNotNone(mgr.custom_model)
        await asyncio.wait_for(unload, 1)
        self.assertEqual(mgr.state, ModelState.UNLOADED)

    async def test_last_used_updated_on_release_and_timer_starts_then(self):
        clock = _IdleClock()
        mgr = _manager(gpu=0.05, cpu=-1, managers=self.managers)
        async with mgr.use():
            await _spin(0.1)
            started = mgr._last_used
        self.assertGreater(mgr._last_used, started)
        clock.install(self, mgr)  # the keep-alive wait now only passes when released
        await _spin(0.02)
        self.assertEqual(mgr.state, ModelState.GPU)
        await clock.release(mgr, lambda: mgr.state == ModelState.CPU)


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class KeepAliveTests(_AsyncManagerTests):
    async def test_gpu_forever_never_unloads(self):
        for cpu in (0, 0.01):
            mgr = _manager(gpu=-1, cpu=cpu, managers=self.managers)
            await mgr.ensure_gpu()
            await _spin()
            self.assertEqual(mgr.state, ModelState.GPU, f"cpu={cpu}")
            self.assertIsNotNone(mgr.base_model)

    async def test_cpu_stage_after_demotion(self):
        clock = _IdleClock()
        mgr = _manager(gpu=0.03, cpu=0.05, managers=self.managers)
        async with mgr.use():
            pass
        clock.install(self, mgr)  # no wall-clock slack: each stage waits for its release
        await _spin(0.02)
        self.assertEqual(mgr.state, ModelState.GPU)
        await clock.release(mgr, lambda: mgr.state == ModelState.CPU)
        await _spin(0.02)
        self.assertEqual(mgr.state, ModelState.CPU)
        await clock.release(mgr, lambda: mgr.state == ModelState.UNLOADED)


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class EvictCpuStageTests(_AsyncManagerTests):
    """#52: /admin/evict starts the CPU stage, even with the GPU keep-alive pinned."""

    async def test_evict_with_gpu_pinned_unloads_after_cpu_keep_alive(self):
        clock = _IdleClock()
        mgr = _manager(gpu=-1, cpu=0.05, managers=self.managers)
        await mgr.demote_to_cpu()
        self.assertEqual(mgr.state, ModelState.CPU)
        clock.install(self, mgr)
        await _spin(0.02)
        self.assertEqual(mgr.state, ModelState.CPU)
        await clock.release(mgr, lambda: mgr.state == ModelState.UNLOADED)

    async def test_evict_with_zero_cpu_keep_alive_unloads_at_once(self):
        mgr = _manager(gpu=120, cpu=0, managers=self.managers)
        await mgr.demote_to_cpu()
        await _spin(0.02)
        self.assertEqual(mgr.state, ModelState.UNLOADED)

    async def test_evict_with_negative_cpu_keep_alive_stays_on_cpu(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        await mgr.demote_to_cpu()
        await _spin()
        self.assertEqual(mgr.state, ModelState.CPU)
        self.assertIsNotNone(mgr.base_model)

    async def test_use_during_the_cpu_stage_cancels_the_unload(self):
        mgr = _manager(gpu=-1, cpu=0.05, managers=self.managers)
        await mgr.demote_to_cpu()
        async with mgr.use():
            await _spin(0.08)
            self.assertEqual(mgr.state, ModelState.GPU)
        await _spin(0.08)
        self.assertEqual(mgr.state, ModelState.GPU)

    async def test_evict_when_not_on_gpu_arms_nothing(self):
        mgr = _manager(gpu=-1, cpu=0, managers=self.managers)
        mgr._state = ModelState.UNLOADED
        await mgr.demote_to_cpu()
        self.assertIsNone(mgr._evict_task)


def _blocking_move(mgr: TTSModelManager):
    """Replace ``mgr._move_to_device`` with one that blocks its worker thread until released."""
    import threading

    started, release = threading.Event(), threading.Event()
    real = mgr._move_to_device

    def move(device):
        started.set()
        release.wait(5)
        real(device)

    mgr._move_to_device = move
    return started, release


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class MoveCancelTests(_AsyncManagerTests):
    """202b6e1e0f: a caller cancelled mid-move must not leave _state naming the old device."""

    async def test_cancelled_demote_still_lands_on_cpu(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        started, release = _blocking_move(mgr)
        t = asyncio.create_task(mgr.demote_to_cpu())
        await _until(started.is_set)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        release.set()
        await _until(lambda: str(mgr.base_model.model.device) == "cpu")
        await _until(lambda: mgr.state == ModelState.CPU)

    async def test_cancelled_promote_still_lands_on_gpu(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        mgr._move_to_device("cpu")
        mgr._state = ModelState.CPU
        started, release = _blocking_move(mgr)

        async def gen():
            async with mgr.use():
                pass

        t = asyncio.create_task(gen())
        await _until(started.is_set)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        release.set()
        await _until(lambda: str(mgr.base_model.model.device) == "cuda:0")
        await _until(lambda: mgr.state == ModelState.GPU)

    async def test_request_after_cancelled_demote_promotes_again(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        started, release = _blocking_move(mgr)
        t = asyncio.create_task(mgr.demote_to_cpu())
        await _until(started.is_set)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        release.set()
        await _until(lambda: str(mgr.base_model.model.device) == "cpu")
        async with mgr.use():
            self.assertEqual(mgr.state, ModelState.GPU)
            self.assertEqual(str(mgr.base_model.model.device), "cuda:0")

    async def test_cancelled_demote_still_runs_the_cpu_stage(self):
        mgr = _manager(gpu=-1, cpu=0.05, managers=self.managers)
        started, release = _blocking_move(mgr)
        t = asyncio.create_task(mgr.demote_to_cpu())
        await _until(started.is_set)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        release.set()
        await _until(lambda: mgr.state == ModelState.UNLOADED)


class CloneVoiceTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(tts_server.app)
        self.files = {"audio": ("a.wav", _wav(), "audio/wav")}
        # No S3 here: these clones belong to nobody (tests/test_clones.py checks the owner rule).
        patcher = mock.patch.object(tts_server, "_owned_by_another", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _post(self, **data):
        return self.client.post("/clone-voice", files=self.files, data=data)

    def test_rejects_bad_companion_ids(self):
        with mock.patch.object(tts_server, "_s3_object_exists") as exists:
            for bad in ("../other", "a/b", "", "x" * 65, "a b", "a.b"):
                r = self._post(companion_id=bad)
                self.assertEqual(r.status_code, 422, bad)
            exists.assert_not_called()

    def test_refuses_to_overwrite_existing_clone(self):
        with (
            mock.patch.object(tts_server, "_s3_object_exists", return_value=True) as exists,
            mock.patch.object(tts_server, "_clone_voice_leased") as leased,
        ):
            r = self._post(companion_id="alice_1")
        self.assertEqual(r.status_code, 409)
        exists.assert_called_once_with("voice_clones/alice_1/prompt.safetensors")
        leased.assert_not_called()

    def test_new_or_replace_proceeds(self):
        async def fake_leased(
            audio, reference_text, companion_id, s3_key, voice_name="", owner=None, consent_id=None, replace=False
        ):
            return {"voice_clone_id": s3_key}

        tts_server._mgr._state = ModelState.GPU
        try:
            for exists_val, data in ((False, {}), (True, {"replace": "true"})):
                with (
                    mock.patch.object(tts_server, "_s3_object_exists", return_value=exists_val),
                    mock.patch.object(tts_server, "_clone_voice_leased", side_effect=fake_leased),
                ):
                    r = self._post(companion_id="Bob-2", **data)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["voice_clone_id"], "voice_clones/Bob-2/prompt.pt")
        finally:
            tts_server._mgr._state = ModelState.UNLOADED
            tts_server._mgr._idle.set()

    def test_concurrent_clones_of_one_id_are_serialised(self):
        # The existence check and the upload run under one per-id lock, so the
        # second replace=false request sees the first one's clone and gets 409.
        import asyncio

        stored = set()

        def exists(key):
            return key in stored

        async def fake_leased(
            audio, reference_text, companion_id, s3_key, voice_name="", owner=None, consent_id=None, replace=False
        ):
            await asyncio.sleep(0.05)  # "compute latents"
            stored.add(s3_key)
            return {"voice_clone_id": s3_key}

        async def run():
            files = {"audio": ("a.wav", _wav(), "audio/wav")}
            import httpx

            transport = httpx.ASGITransport(app=tts_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return await asyncio.gather(
                    *(c.post("/clone-voice", files=files, data={"companion_id": "bob"}) for _ in range(2))
                )

        tts_server._mgr._state = ModelState.GPU
        try:
            with (
                mock.patch.object(tts_server, "_s3_object_exists", side_effect=exists),
                mock.patch.object(tts_server, "_clone_voice_leased", side_effect=fake_leased),
            ):
                codes = sorted(r.status_code for r in asyncio.run(run()))
            self.assertEqual(codes, [200, 409])
        finally:
            tts_server._mgr._state = ModelState.UNLOADED
            tts_server._mgr._idle.set()


class SynthesiseFileIoTests(unittest.TestCase):
    """630f3c112e: the WAV is written and read back off the event loop, not on it."""

    def test_synthesise_does_no_file_io_on_the_event_loop_thread(self):
        import builtins
        import io
        import tempfile
        import threading

        import numpy as np
        import soundfile as sf

        loop_thread = None  # set by main() before synthesise() runs, so I/O ahead of generation is classified too
        generated = False
        on_loop, off_loop = [], []

        def spy(name, real):
            def wrapper(*args, **kwargs):
                (on_loop if threading.get_ident() == loop_thread else off_loop).append(name)
                return real(*args, **kwargs)

            return wrapper

        async def fake_generate(req, identity=None, consumer=None):
            nonlocal generated
            generated = True
            return np.zeros(2400, dtype="<f4"), 24000

        async def main():
            nonlocal loop_thread
            loop_thread = threading.get_ident()
            return await tts_server.synthesise(tts_server.SynthesiseRequest(text="hi", speaker="ryan"))

        uploaded = {}

        def fake_upload(data, key, *a):
            uploaded["bytes"] = data
            return f"s3://bucket/{key}"

        # Every way the WAV can reach the disk, not just a bare open() in tts_server:
        # soundfile writes through libsndfile, tempfile opens through io.open.
        targets = [
            (builtins, "open"),
            (io, "open"),
            (os, "open"),
            (os, "unlink"),
            (tempfile, "NamedTemporaryFile"),
            (sf, "write"),
            (sf, "read"),
            (sf, "info"),
            (sf, "SoundFile"),
        ]
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tts_server, "_generate_audio", fake_generate))
            stack.enter_context(mock.patch.object(tts_server, "_upload_to_s3", fake_upload))
            for module, name in targets:
                label = f"{module.__name__}.{name}"
                stack.enter_context(mock.patch.object(module, name, spy(label, getattr(module, name))))
            out = asyncio.run(main())

        self.assertTrue(generated)
        self.assertEqual(on_loop, [])
        # The spies did see the WAV being written and read back, on another thread:
        # an empty on_loop means something only if the I/O was observed at all.
        self.assertIn("soundfile.write", off_loop)
        self.assertTrue({"builtins.open", "io.open"} & set(off_loop), off_loop)
        self.assertAlmostEqual(out["duration"], 0.1, places=3)
        self.assertTrue(uploaded["bytes"].startswith(b"RIFF"))


class GenerationErrorMappingTests(unittest.TestCase):
    def answer(self, exc):
        with mock.patch.object(tts_server, "_gpu_memory_info", return_value=None):
            resp = tts_server._generation_error(exc, "req-1")
        return resp.status_code, json.loads(resp.body)

    def test_only_an_out_of_memory_is_a_retryable_oom(self):
        self.assertEqual(self.answer(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))[0], 503)
        for fatal in ("CUDA error: device-side assert triggered", "CUDA error: an illegal memory access"):
            status, body = self.answer(RuntimeError(fatal))
            self.assertEqual(status, 500, fatal)
            self.assertNotIn("OOM", body["error"])
            self.assertEqual(body["request_id"], "req-1")

    def test_only_the_servers_own_refusals_reach_the_client(self):
        status, body = self.answer(tts_server.RequestRefused("Voice clone prompt not found: voice_clones/a/prompt.pt"))
        self.assertEqual((status, body["request_id"]), (422, "req-1"))
        self.assertIn("Voice clone prompt not found", body["error"])

        status, body = self.answer(ValueError("cannot open /srv/secret/clone.wav on cuda:0"))
        self.assertEqual((status, body["request_id"]), (422, "req-1"))
        self.assertNotIn("/srv/secret", body["error"])

    def test_no_speaker_and_no_listed_speakers_is_422(self):
        custom = mock.Mock()
        custom.get_supported_speakers.return_value = None
        with (
            mock.patch.object(tts_server, "_mgr", mock.Mock(custom_model=custom)),
            mock.patch.object(tts_server, "DEFAULT_SPEAKER", ""),
        ):
            resp = asyncio.run(tts_server._plan_generation(tts_server.SynthesiseRequest(text="hi"), "req-1"))
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(json.loads(resp.body)["available_speakers"], [])


class S3CredentialTests(unittest.TestCase):
    """No fallback to MinIO's stock root credentials."""

    def test_missing_credentials_are_refused(self):
        for key, secret in (("", ""), ("key", ""), ("", "secret")):
            with (
                mock.patch.object(tts_server, "S3_ACCESS_KEY_ID", key),
                mock.patch.object(tts_server, "S3_SECRET_ACCESS_KEY", secret),
                mock.patch.object(tts_server, "_s3_client", None),
            ):
                with self.assertRaisesRegex(RuntimeError, "S3_ACCESS_KEY_ID"):
                    tts_server._require_s3_credentials()
                with self.assertRaisesRegex(RuntimeError, "S3_ACCESS_KEY_ID"):
                    tts_server._get_s3_client()

    def test_module_has_no_default_credentials(self):
        import importlib

        env = {k: v for k, v in os.environ.items() if k not in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")}
        with mock.patch.dict(os.environ, env, clear=True):
            spec = importlib.util.spec_from_file_location("tts_server_noenv", tts_server.__file__)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        self.assertEqual((module.S3_ACCESS_KEY_ID, module.S3_SECRET_ACCESS_KEY), ("", ""))

    def test_startup_fails_without_credentials(self):
        async def start():
            async with tts_server.lifespan(tts_server.app):
                pass

        with (
            mock.patch.object(tts_server, "S3_ACCESS_KEY_ID", ""),
            mock.patch.object(tts_server, "S3_SECRET_ACCESS_KEY", ""),
            self.assertRaisesRegex(RuntimeError, "S3_ACCESS_KEY_ID"),
        ):
            asyncio.run(start())

    def test_configured_credentials_reach_boto3(self):
        boto3 = mock.Mock()
        with (
            mock.patch.object(tts_server, "S3_ACCESS_KEY_ID", "key"),
            mock.patch.object(tts_server, "S3_SECRET_ACCESS_KEY", "secret"),
            mock.patch.object(tts_server, "_s3_client", None),
            mock.patch.dict(sys.modules, {"boto3": boto3}),
        ):
            tts_server._get_s3_client()
        kwargs = boto3.client.call_args.kwargs
        self.assertEqual((kwargs["aws_access_key_id"], kwargs["aws_secret_access_key"]), ("key", "secret"))


@mock.patch.object(tts_server, "DEVICE", "cuda:0")
class FailedTransitionTests(_AsyncManagerTests):
    """A load or move that fails part-way must not leave weights resident."""

    async def test_partial_load_failure_frees_the_base_model(self):
        mgr = TTSModelManager()
        self.managers.append(mgr)
        mgr.keep_alive_gpu, mgr.keep_alive_cpu = -1, -1
        seen_on_entry = []

        def load(device):
            seen_on_entry.append(mgr._base_model)
            mgr._base_model = FakeWrapper()  # base loads…
            if len(seen_on_entry) == 1:
                raise RuntimeError("CUDA out of memory")  # …custom_voice does not
            mgr._custom_model = FakeWrapper()

        mgr._load = load
        with self.assertRaises(RuntimeError):
            async with mgr.use():
                pass
        self.assertEqual(mgr.state, ModelState.ERROR)
        self.assertIsNone(mgr.base_model)
        self.assertIsNone(mgr.custom_model)

        async with mgr.use():
            self.assertEqual(mgr.state, ModelState.GPU)
        self.assertEqual(seen_on_entry, [None, None])  # the retry did not load beside an old copy

    async def test_a_failed_load_keeps_no_half_built_model_alive(self):
        # The load task keeps its exception, whose traceback reaches from_pretrained's frames and what they built. The
        # retry without sdpa chains the first attempt's exception, with frames of its own.
        mgr = TTSModelManager()
        self.managers.append(mgr)
        mgr.keep_alive_gpu, mgr.keep_alive_cpu = -1, -1
        built = []

        def from_pretrained(error):
            half_built = FakeWrapper()
            built.append(weakref.ref(half_built))
            raise error

        def load(device):
            try:
                from_pretrained(ValueError("no sdpa"))
            except ValueError:
                from_pretrained(RuntimeError("CUDA out of memory"))

        alive_when_freeing = []
        free = mgr._free_models

        def free_models():
            alive_when_freeing.extend(ref() is not None for ref in built)
            free()

        mgr._load, mgr._free_models = load, free_models
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            await mgr.ensure_gpu()
        self.assertEqual(alive_when_freeing, [False, False])  # so the cache release can return their memory
        self.assertEqual(mgr.state, ModelState.ERROR)

    async def test_failed_promotion_frees_the_models(self):
        mgr = _manager(gpu=-1, cpu=-1, managers=self.managers)
        mgr._state = ModelState.CPU

        def move(device):
            raise RuntimeError("CUDA out of memory")

        mgr._move_to_device = move
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            async with mgr.use():
                pass
        self.assertEqual(mgr._in_use, 0)
        self.assertEqual(mgr.state, ModelState.ERROR)  # not "cpu" with weights half on the GPU
        self.assertIsNone(mgr.base_model)
        self.assertIsNone(mgr.custom_model)
        self.assertFalse(mgr.is_ready)

    async def test_failed_idle_demotion_is_logged_and_frees_the_models(self):
        mgr = _manager(gpu=0.01, cpu=-1, managers=self.managers)

        def move(device):
            raise RuntimeError("cannot allocate memory")

        mgr._move_to_device = move
        with mock.patch.object(tts_server, "logger") as log:
            async with mgr.use():
                pass
            task = mgr._evict_task
            await asyncio.wait_for(asyncio.shield(task), 2)
            self.assertIsNone(task.exception())  # not an unretrieved task exception
            events = [c.args[0] for c in log.error.call_args_list]
        self.assertIn("tts_eviction_failed", events)
        self.assertEqual(mgr.state, ModelState.ERROR)
        self.assertIsNone(mgr.base_model)


class _Models:
    def __init__(self, base=None, custom=None):
        self.base_model, self.custom_model, self.state = base, custom, ModelState.GPU


class GenerationErrorTests(unittest.TestCase):
    def _run(self, models, **req):
        import json

        with mock.patch.object(tts_server, "_mgr", models), mock.patch.object(tts_server, "DEFAULT_SPEAKER", ""):
            out = asyncio.run(tts_server._generate_audio_leased(tts_server.SynthesiseRequest(**req)))
        self.assertIsInstance(out, tts_server.JSONResponse)
        return out.status_code, json.loads(out.body)

    def test_empty_model_output_is_a_structured_error(self):
        custom = mock.Mock()
        custom.generate_custom_voice.return_value = ([], 24000)
        status, body = self._run(_Models(custom=custom), text="…", speaker="ryan")
        self.assertEqual(status, 500)
        self.assertEqual(body["error"], "TTS produced no audio")
        self.assertTrue(body["request_id"])

    @staticmethod
    def _custom(size="1b7"):
        """A CustomVoice wrapper as qwen-tts has it: the size lives on ``.model.tts_model_size``."""
        custom = mock.Mock()
        custom.model.tts_model_size = size
        return custom

    def test_voice_design_without_speakers_is_503(self):
        custom = self._custom()
        custom.get_supported_speakers.return_value = []
        status, body = self._run(_Models(custom=custom), text="hi", voice_description="a calm voice")
        self.assertEqual(status, 503)
        self.assertIn("no speaker", body["error"])
        custom.generate_custom_voice.assert_not_called()

    def test_voice_design_steers_the_first_speaker(self):
        import numpy as np

        custom = self._custom()
        custom.get_supported_speakers.return_value = ["vivian", "ryan"]
        custom.generate_custom_voice.return_value = ([np.zeros(10, dtype="<f4")], 24000)
        with (
            mock.patch.object(tts_server, "_mgr", _Models(custom=custom)),
            mock.patch.object(tts_server, "DEFAULT_SPEAKER", ""),
        ):
            req = tts_server.SynthesiseRequest(text="hi", voice_description="a calm voice", emotion="happy")
            audio, rate = asyncio.run(tts_server._generate_audio_leased(req))
        self.assertEqual((len(audio), rate), (10, 24000))
        kw = custom.generate_custom_voice.call_args.kwargs
        self.assertEqual(kw["speaker"], "ryan")
        self.assertEqual(kw["instruct"], f"a calm voice. {tts_server.EMOTION_TO_INSTRUCTION['happy']}")

    def test_voice_design_never_uses_base_even_when_it_is_loaded(self):
        """#31: qwen-tts refuses generate_voice_design on Base, so every designed voice failed with Base loaded."""
        import numpy as np

        base = mock.Mock(spec=["generate_voice_clone"])  # no generate_voice_design, as the real Base model
        custom = self._custom()
        custom.generate_custom_voice.return_value = ([np.zeros(10, dtype="<f4")], 24000)
        with (
            mock.patch.object(tts_server, "_mgr", _Models(base=base, custom=custom)),
            mock.patch.object(tts_server, "DEFAULT_SPEAKER", "vivian"),
        ):
            req = tts_server.SynthesiseRequest(text="hi", voice_description="a gravelly old sailor")
            audio, rate = asyncio.run(tts_server._generate_audio_leased(req))
        self.assertEqual(len(audio), 10)
        self.assertEqual(custom.generate_custom_voice.call_args.kwargs["instruct"], "a gravelly old sailor")
        base.generate_voice_clone.assert_not_called()

    def test_voice_design_on_the_06b_model_is_422_not_silently_ignored(self):
        """qwen-tts drops instruct for the 0.6B CustomVoice model: a description would change nothing."""
        custom = self._custom("0b6")
        status, body = self._run(_Models(custom=custom), text="hi", voice_description="a calm voice", speaker="ryan")
        self.assertEqual(status, 422)
        self.assertIn("1.7b", body["error"])
        custom.generate_custom_voice.assert_not_called()

    def test_without_a_size_on_the_model_tts_model_size_decides(self):
        custom = mock.Mock(spec=["generate_custom_voice", "get_supported_speakers"])
        for size, ignored in (("0.6b", True), ("1.7b", False)):
            with mock.patch.object(tts_server, "MODEL_SIZE", size):
                self.assertIs(tts_server._instruct_ignored(custom), ignored)

    def test_voice_design_without_custom_voice_is_503(self):
        base = mock.Mock(spec=["generate_voice_clone"])
        status, body = self._run(_Models(base=base), text="hi", voice_description="a calm voice")
        self.assertEqual(status, 503)
        self.assertIn("CustomVoice", body["error"])

    def test_internal_exception_text_stays_out_of_the_response(self):
        secret = "/srv/models/private/clone.pt"
        for exc, status in (
            (OSError(f"cannot read {secret}"), 500),
            (RuntimeError(f"shape mismatch at {secret}"), 500),
            (RuntimeError(f"CUDA out of memory at {secret}"), 503),
        ):
            custom = mock.Mock()
            custom.generate_custom_voice.side_effect = exc
            with (
                mock.patch.object(tts_server, "_gpu_memory_info", return_value=None),
                mock.patch.object(tts_server, "logger") as log,
            ):
                got, body = self._run(_Models(custom=custom), text="hi", speaker="ryan")
            self.assertEqual(got, status, exc)
            self.assertNotIn("/srv/models", str(body), exc)
            self.assertNotIn("detail", body)
            # The full text is in the log, under the id the client was given.
            logged = log.error.call_args
            self.assertIn(secret, logged.kwargs["error"])
            self.assertEqual(logged.kwargs["request_id"], body["request_id"])


if __name__ == "__main__":
    unittest.main()


class ListSpeakersTests(unittest.TestCase):
    """GET /speakers reports each speaker's native language, not "en" for all of them."""

    def test_each_speaker_has_its_native_language_and_unknown_is_null(self):
        class _Leased(_Models):
            @contextlib.asynccontextmanager
            async def use(self):
                yield

        custom = mock.Mock()
        custom.get_supported_speakers.return_value = ["vivian", "Ryan", "ono_anna", "sohee", "someone_new"]
        with (
            mock.patch.object(tts_server, "_mgr", _Leased(custom=custom)),
            mock.patch.object(tts_server, "_get_supported_languages", return_value=["en", "zh"]),
        ):
            body = asyncio.run(tts_server.list_speakers())
        langs = {s["id"]: s["language"] for s in body["speakers"]}
        self.assertEqual(langs, {"vivian": "zh", "Ryan": "en", "ono_anna": "ja", "sohee": "ko", "someone_new": None})
