"""The upload routes refuse an oversized body with 413 before it is parsed, so a caller with no clone token can't make
the engine spool an unlimited multipart body before the 401 (_UploadBodyCap)."""

import pytest
import xtts_server as SERVER
from fastapi.testclient import TestClient

ROUTES = ("/clone-voice", "/analyze-clips", "/clones/import")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef")
    monkeypatch.setattr(SERVER, "_FORM_SLACK", 0)
    monkeypatch.setattr(SERVER, "CLIP_MAX_BYTES", 64)
    monkeypatch.setattr(SERVER, "MAX_CLIPS", 1)
    monkeypatch.setattr(SERVER, "_MAX_ARCHIVE_BYTES", 64)
    return TestClient(SERVER.app)


@pytest.mark.parametrize("path", ROUTES)
def test_a_declared_length_over_the_cap_is_413_without_a_token(client, path):
    r = client.post(path, content=b"x" * 65, headers={"Content-Type": "application/octet-stream"})
    assert r.status_code == 413


@pytest.mark.parametrize("path", ROUTES)
def test_a_streamed_body_over_the_cap_is_413(client, path):
    def chunks():
        for _ in range(10):
            yield b"x" * 16

    # Chunked (no Content-Length) multipart: the form parser reads it, and the count stops it at the cap.
    r = client.post(path, content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413


def test_a_malformed_content_length_is_400(client):
    r = client.post("/clone-voice", content=b"", headers={"Content-Length": "abc"})
    assert r.status_code == 400


def test_a_small_body_without_a_token_still_reaches_the_token_check(client):
    assert client.post("/clone-voice", content=b"x").status_code == 401
