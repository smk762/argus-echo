"""The upload routes refuse an oversized body with 413 before it is parsed, so a caller with no clone token can't make
the engine spool an unlimited multipart body before the 401 (argus_cortex.server.BodyCap)."""

import asyncio
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import tts_server as SERVER  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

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


def test_duplicate_content_length_headers_are_400():
    sent = []

    async def app(scope, receive, send):
        raise AssertionError("duplicate Content-Length must not reach the app")

    async def receive():
        return {"type": "http.request", "body": b"x", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/clone-voice",
        "headers": [(b"content-length", b"1000"), (b"content-length", b"1")],
    }
    cap = SERVER.BodyCap(app, path_caps=SERVER._UPLOAD_BODY_CAPS, methods=("POST",), error_key="error", what="upload")
    asyncio.run(cap(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400


def test_a_small_body_without_a_token_still_reaches_the_token_check(client):
    assert client.post("/clone-voice", content=b"x").status_code == 401


def test_an_over_cap_body_after_a_response_started_closes_without_a_second_start(monkeypatch):
    """A handler that sends http.response.start before it finishes reading the body must not get a 413 start
    on the same connection. The over-cap error propagates so the server drops the connection instead."""
    monkeypatch.setattr(SERVER, "_FORM_SLACK", 0)
    monkeypatch.setattr(SERVER, "CLIP_MAX_BYTES", 64)
    monkeypatch.setattr(SERVER, "MAX_CLIPS", 1)
    sent = []

    async def early(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"partial", "more_body": True})
        await receive()  # this chunk is over the cap
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    cap = SERVER.BodyCap(early, path_caps=SERVER._UPLOAD_BODY_CAPS, methods=("POST",), error_key="error", what="upload")
    chunks = [{"type": "http.request", "body": b"x" * 80, "more_body": False}]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/clone-voice", "headers": []}

    async def run():
        try:
            await cap(scope, receive, send)
        except SERVER.TooLarge:
            return True
        return False

    closed = asyncio.run(run())
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert starts == [{"type": "http.response.start", "status": 200, "headers": []}]
    assert closed  # raised so the server closes; a 413 start was not sent
    assert not any(m.get("more_body") is False for m in sent)


@pytest.mark.parametrize("lengths", [[b"1000", b"1"], [b"1e9"]], ids=["duplicate", "not a number"])
def test_an_ambiguous_content_length_closes_the_connection(lengths):
    # The body stays unread, so on a kept-alive connection its bytes could be taken for the next request.
    sent = []

    async def app(scope, receive, send):
        raise AssertionError("the request must not reach the app")

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/clone-voice",
        "headers": [(b"content-length", value) for value in lengths],
    }
    cap = SERVER.BodyCap(app, path_caps=SERVER._UPLOAD_BODY_CAPS, methods=("POST",), error_key="error", what="upload")
    asyncio.run(cap(scope, None, send))
    assert sent[0]["status"] == 400
    assert (b"connection", b"close") in sent[0]["headers"]
