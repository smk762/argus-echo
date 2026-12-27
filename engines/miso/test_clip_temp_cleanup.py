"""/analyze-clips must not leak the temp file of a clip whose write fails.

A write that raises (ENOSPC on the temp volume) left the partially written file behind: its path
used to be appended only after ``f.write(data)``, so the ``finally`` that unlinks ``raw_paths``
never saw it. The mock makes the write fail while the file really exists on disk, so the leak is
observable as a file left in the temp directory.
"""

import os
import tempfile

from fastapi.testclient import TestClient

import miso_server as srv

CLIP = b"RIFF\x00\x00\x00\x00WAVE"


class _WriteFails:
    """The real temp file, with the context manager and ``name`` the route uses, but no write."""

    def __init__(self, f):
        self._f = f

    def __enter__(self):
        self._f.__enter__()
        return self

    def __exit__(self, *exc):
        return self._f.__exit__(*exc)

    @property
    def name(self):
        return self._f.name

    def write(self, data):
        raise OSError(28, "No space left on device")  # ENOSPC: temp storage is full


def test_a_clip_write_that_fails_leaves_no_temp_file(monkeypatch, tmp_path):
    real = tempfile.NamedTemporaryFile

    def exploding(*args, **kwargs):
        return _WriteFails(real(*args, dir=str(tmp_path), **kwargs))

    async def fake_read_upload(upload, *args, **kwargs):
        return CLIP

    monkeypatch.setattr(srv.tempfile, "NamedTemporaryFile", exploding)
    monkeypatch.setattr(srv, "read_upload", fake_read_upload)
    client = TestClient(srv.app, raise_server_exceptions=False)

    r = client.post("/analyze-clips", files=[("audio", ("a.wav", CLIP, "audio/wav"))])

    assert r.status_code == 500, r.text
    assert os.listdir(tmp_path) == [], "the partially written clip temp file was left behind"
