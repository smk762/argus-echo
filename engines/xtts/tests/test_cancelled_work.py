"""A request cancelled while its model work runs on a thread (the client went away) must keep the model lease and
its temp files until that thread finishes: cancelling the await doesn't stop the thread, which is still reading
the files on the GPU. No model or torch; the work is a stub that blocks until the test lets it go."""

import asyncio
import io
import os
import threading
from contextlib import asynccontextmanager

import pytest
import xtts_server as xs
from starlette.datastructures import UploadFile


class _Mgr:
    """Counts leases; the work records whether its lease was still held while it ran."""

    state = xs.ModelState.GPU

    def __init__(self) -> None:
        self.active = 0

    @asynccontextmanager
    async def lease(self, device=None):
        self.active += 1
        try:
            yield "cuda"
        finally:
            self.active -= 1


def _clips(n: int) -> list[UploadFile]:
    return [UploadFile(io.BytesIO(b"RIFF" + b"\0" * 64), filename=f"c{i}.wav") for i in range(n)]


def _run(monkeypatch, route, work_name, make_call):
    mgr = _Mgr()
    monkeypatch.setattr(xs, "_mgr", mgr)
    started, go = threading.Event(), threading.Event()
    seen: dict = {}

    def work(paths, *_):
        seen["paths"] = list(paths)
        started.set()
        assert go.wait(5), "the test never let the work finish"
        # Still running after the request was cancelled: the lease and the files must still be there.
        seen["leased"] = mgr.active
        seen["files"] = [os.path.exists(p) for p in paths]
        raise RuntimeError("stub analysis failed after the client left")

    monkeypatch.setattr(xs, work_name, work)

    async def scenario():
        task = asyncio.create_task(make_call())
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done(), f"{route} gave up while its thread still held the model"
        assert mgr.active == 1, "the lease was released while the thread still ran"
        assert all(os.path.exists(p) for p in seen["paths"]), "temp files were unlinked under the running thread"
        go.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert seen["leased"] == 1
    assert seen["files"] == [True] * len(seen["paths"])
    assert mgr.active == 0
    assert not any(os.path.exists(p) for p in seen["paths"]), "temp files outlived the request"


def test_a_cancelled_analysis_keeps_the_lease_and_files_until_its_thread_ends(monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _run(monkeypatch, "/analyze-clips", "_analyze_clips", lambda: xs.analyze_clips(audio=_clips(2)))


def test_a_cancelled_clone_keeps_the_lease_and_files_until_its_thread_ends(monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(xs, "PREPROCESS", False)
    monkeypatch.setattr(xs, "_audio_duration", lambda path: 10.0)
    monkeypatch.setattr(xs, "_owned_by_another", lambda companion_id, consumer: False)  # no S3 here
    _run(
        monkeypatch,
        "/clone-voice",
        "_conditioning_latents",
        lambda: xs.clone_voice(
            audio=_clips(2), reference_text="", companion_id="abc", voice_name="", consent_id="", consumer=None
        ),
    )
