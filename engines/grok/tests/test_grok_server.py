"""The Grok engine against a fake api.x.ai (an httpx MockTransport): no key, GPU or network needed."""

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import anyio  # noqa: E402
import grok_server as gs  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import structlog  # noqa: E402
from argus_cortex.gpu_wire import ResidentHealth  # noqa: E402
from argus_cortex.service import ServiceHealth  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

KEY = "xai-test-secret-key-0123456789"
PCM = (np.array([0, 16384, -16384, 32767, -32768, 8192], dtype="<i2")).tobytes()


class FakeXai:
    """Records each request; answers per path from `routes`, a {(method, path): handler or Response} map."""

    def __init__(self):
        self.seen: list[httpx.Request] = []
        self.routes: dict = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        answer = self.routes.get((request.method, request.url.path))
        if answer is None:
            return httpx.Response(404, json={"error": "no route"})
        return answer(request) if callable(answer) else answer

    def bodies(self, path: str) -> list[dict]:
        return [json.loads(r.content) for r in self.seen if r.url.path == path]


async def _chunks(parts):
    for p in parts:
        yield p


@pytest.fixture
def xai(monkeypatch, tmp_path):
    fake = FakeXai()
    monkeypatch.setattr(gs, "transport", httpx.MockTransport(fake))
    monkeypatch.setattr(gs, "DATA_DIR", tmp_path)
    monkeypatch.setattr(gs, "_voices_cache", (None, []))
    monkeypatch.setattr(gs, "_rejected_auth", None)
    monkeypatch.setenv("XAI_API_KEY", KEY)
    yield fake
    asyncio.run(gs._close_client())


@pytest.fixture
def client():
    return TestClient(gs.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _release_xai_client():
    # A loop-per-test suite would otherwise leave the pooled client to GC, which cannot aclose() a dead loop.
    yield
    asyncio.run(gs._close_client())


def _tts_ok(parts=(PCM,)):
    # Split chunks, odd lengths included, as a network delivers them.
    return lambda request: httpx.Response(200, content=_chunks(list(parts)), headers={"content-type": "audio/pcm"})


# ── health ──


def test_health_is_resident_and_service_health_and_advertises_tts(xai, client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    ResidentHealth.model_validate(body)
    health = ServiceHealth.model_validate(body)
    assert (health.service, health.status, health.capability_names) == ("argus-echo", "ok", ("tts",))
    assert body["capabilities"] == ["tts"]
    assert (body["engine"], body["device"], body["hosted"]) == ("grok", "remote", True)
    assert body["model_state"] == "cpu" and body["busy"] is False
    assert "gpu" not in body  # no CUDA device: ResidentHealth omits the block
    assert xai.seen == []  # /health never calls xAI


def test_health_says_whether_synthesis_needs_a_token_and_the_default_daily_budget(xai, client, monkeypatch):
    assert gs.DAILY_CHARS == 250_000  # no GROK_DAILY_CHARS in the test environment: the default
    assert client.get("/health").json()["daily_chars"]["limit"] == 250_000
    assert client.get("/health").json()["synthesis_token_required"] is False  # conftest's GROK_SYNTHESIS_INSECURE=1
    monkeypatch.setenv("GROK_SYNTHESIS_INSECURE", "")
    assert client.get("/health").json()["synthesis_token_required"] is True
    monkeypatch.setenv("GROK_SYNTHESIS_INSECURE", "1")
    monkeypatch.setenv("ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef")
    assert client.get("/health").json()["synthesis_token_required"] is True  # a configured token wins


def test_a_refused_caller_costs_nothing(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef")
    before = gs._spent_today()
    for path in ("/synthesise", "/synthesise/stream"):
        assert client.post(path, json={"text": "hello"}).status_code == 401
    assert xai.seen == [] and gs._spent_today() == before


def test_health_lists_xais_languages_and_the_fields_grok_honours(xai, client):
    body = client.get("/health").json()
    assert len(body["languages"]) == 20 and "auto" not in body["languages"]
    assert {"en", "pt-BR", "es-MX", "ar-EG"} <= set(body["languages"])
    for code in body["languages"]:
        assert gs.normalise_language(code) == code  # each is a code Grok sends to xAI as is
    assert "seed" not in body["honoured_fields"]  # xAI has none
    assert {"speed", "text_normalization", "replace", "optimize_streaming_latency"} <= set(body["honoured_fields"])
    assert set(body["honoured_fields"]) <= set(gs.SynthesiseRequest.model_fields)


def test_health_without_a_key_is_degraded_and_still_200(xai, client, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert (body["status"], body["model_state"], body["error"]) == ("degraded", "error", "XAI_API_KEY is not set")
    assert body["checks"]["api_key"]["ok"] is False


def test_health_without_a_key_when_the_variable_is_already_absent(xai, client, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    test_health_without_a_key_is_degraded_and_still_200(xai, client, monkeypatch)


# ── synthesis ──


def test_stream_relays_pcm_as_24k_f32le_across_odd_chunk_splits(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok([PCM[:3], PCM[3:4], PCM[4:]])
    r = client.post("/synthesise/stream", json={"text": "hello", "speaker": "ara", "language": "en-US"})
    assert r.status_code == 200
    assert (r.headers["x-sample-rate"], r.headers["x-audio-format"], r.headers["x-channels"]) == (
        "24000",
        "pcm_f32le",
        "1",
    )
    assert r.headers["x-echo-watermark"] == "unknown"  # xAI's default is documented, not checked here
    samples = np.frombuffer(r.content, dtype="<f4")
    np.testing.assert_allclose(samples, [0, 0.5, -0.5, 32767 / 32768, -1.0, 0.25])
    (sent,) = xai.bodies("/v1/tts")
    assert sent["voice_id"] == "ara" and sent["language"] == "en"
    assert sent["output_format"] == {"codec": "pcm", "sample_rate": 24000}
    assert sent["optimize_streaming_latency"] == gs.STREAM_LATENCY
    assert xai.seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_a_clone_wins_over_a_speaker_and_the_default_voice_is_eve(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    client.post("/synthesise/stream", json={"text": "a", "speaker": "rex", "voice_clone_id": "nlbqfwie"})
    client.post("/synthesise/stream", json={"text": "b"})
    assert [b["voice_id"] for b in xai.bodies("/v1/tts")] == ["nlbqfwie", "eve"]


def test_speed_is_clamped_to_xais_range_and_other_engines_fields_are_ignored(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    body = {"text": "a", "speed": 3.0, "voice_description": "deep", "emotion": "happy", "device": "cpu", "seed": 7}
    assert client.post("/synthesise/stream", json=body).status_code == 200
    client.post("/synthesise/stream", json={"text": "a", "speed": 0.2, "replace": {"Argus": "AR-gus"}})
    first, second = xai.bodies("/v1/tts")
    assert first["speed"] == 1.5 and "voice_description" not in first and "seed" not in first
    assert second["speed"] == 0.7 and second["replace"] == {"Argus": "AR-gus"}


def test_stream_latency_is_clamped_to_xais_range_not_refused(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    # Out of xAI's 0-2: clamped, as `speed` is, rather than a 422 or a value xAI would refuse.
    for latency in (9, -1, 0):
        body = {"text": "a", "optimize_streaming_latency": latency}
        assert client.post("/synthesise/stream", json=body).status_code == 200
    client.post("/synthesise/stream", json={"text": "a"})
    assert [b["optimize_streaming_latency"] for b in xai.bodies("/v1/tts")] == [2, 0, 0, gs.STREAM_LATENCY]


def test_unset_or_non_positive_speed_is_not_sent(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    for speed in (None, 0, -1.0):
        assert client.post("/synthesise/stream", json={"text": "a", "speed": speed}).status_code == 200
    assert all("speed" not in b for b in xai.bodies("/v1/tts"))


def test_synthesise_stores_a_wav_and_serves_it(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok([PCM[:5], PCM[5:]])
    r = client.post("/synthesise", json={"text": "hello", "seed": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["format"] == "wav" and body["seed"] is None
    assert body["duration_seconds"] == round(6 / 24000, 3)
    name = body["audio_url"].rsplit("/media/", 1)[1]
    wav_bytes = client.get(f"/media/{name}").content
    with wave.open(io.BytesIO(wav_bytes)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
        assert w.readframes(w.getnframes()) == PCM
    assert "optimize_streaming_latency" not in xai.bodies("/v1/tts")[0]


def test_synthesise_returns_null_seed_even_when_requested(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    for seed in (0, 42):
        r = client.post("/synthesise", json={"text": "hello", "seed": seed})
        assert r.status_code == 200
        assert r.json()["seed"] is None
    assert all("seed" not in b for b in xai.bodies("/v1/tts"))


def test_synthesise_gives_up_on_more_audio_than_the_cap_and_stores_nothing(xai, client, monkeypatch, tmp_path):
    monkeypatch.setattr(gs, "MAX_PCM_BYTES", 8, raising=False)
    xai.routes[("POST", "/v1/tts")] = _tts_ok([PCM[:6], PCM[6:]])  # 12 bytes
    r = client.post("/synthesise", json={"text": "hello"})
    assert r.status_code == 502 and "more than" in r.json()["error"]
    assert list(tmp_path.glob("*.wav")) == []
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY


def test_store_wav_refuses_a_name_that_leaves_the_data_dir(tmp_path, monkeypatch):
    # A caller that passed ../ or an absolute name used to write the WAV outside GROK_DATA_DIR.
    monkeypatch.setattr(gs, "DATA_DIR", tmp_path)
    outside = tmp_path.parent / "escaped.wav"
    outside.unlink(missing_ok=True)
    with pytest.raises(gs.PathRefused):
        gs._store_wav("../escaped.wav", PCM)
    assert not outside.exists()
    assert list(tmp_path.iterdir()) == []
    name = "a" * 32 + ".wav"
    gs._store_wav(name, PCM)
    assert (tmp_path / name).is_file()


def test_media_serves_only_names_it_made(xai, client, tmp_path):
    assert tmp_path == gs.DATA_DIR  # the 404s below are the name check's, not a media root that is somewhere else
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    synthesised = client.post("/synthesise", json={"text": "hello"})
    assert synthesised.status_code == 200
    name = synthesised.json()["audio_url"].rsplit("/media/", 1)[1]
    assert gs._MEDIA_NAME_RE.fullmatch(name)  # the server's own name is one of the forms it allows
    served = client.get(f"/media/{name}")
    assert served.status_code == 200 and served.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(served.content)) as w:
        assert w.readframes(w.getnframes()) == PCM
    planted = "PLANTED-SECRET"
    (tmp_path / "secret.txt").write_text(planted)
    # ..%2Fsecret.txt decodes to ../secret.txt, which joins to DATA_DIR/../secret.txt, not the file above.
    escaped = tmp_path.parent / f"{tmp_path.name}-secret.txt"
    escaped.write_text("ESCAPED-SECRET")
    try:
        for bad in ("secret.txt", "../secret.txt", f"../{escaped.name}", "0" * 32 + ".wav"):
            response = client.get("/media/" + quote(bad, safe=""))
            assert response.status_code == 404, bad
            assert planted.encode() not in response.content
            assert b"ESCAPED-SECRET" not in response.content
    finally:
        escaped.unlink(missing_ok=True)


def test_old_and_surplus_media_is_pruned(xai, monkeypatch, tmp_path):
    monkeypatch.setattr(gs, "MEDIA_MAX_FILES", 2)
    for i in range(4):
        path = tmp_path / f"{i:032x}.wav"
        path.write_bytes(b"x")
        os.utime(path, (1_000_000_000 + i, 1_000_000_000 + i))
    monkeypatch.setattr(gs, "MEDIA_TTL_S", 0)
    gs._prune_media()
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == [f"{2:032x}.wav", f"{3:032x}.wav"]


@pytest.mark.parametrize(
    ("ttl", "max_files", "starts"),
    [("0", "0", False), ("-1", "0", False), ("0", "500", True), ("86400", "0", True)],
)
def test_the_engine_refuses_to_start_with_no_bound_on_stored_media(tmp_path, ttl, max_files, starts):
    env = os.environ | {"GROK_MEDIA_TTL_S": ttl, "GROK_MEDIA_MAX_FILES": max_files, "GROK_DATA_DIR": str(tmp_path)}
    server_dir = os.path.dirname(gs.__file__)
    run = subprocess.run(
        [sys.executable, "-c", "import grok_server"],
        cwd=server_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (run.returncode == 0) is starts, run.stderr
    if not starts:
        assert "ARGUS_ECHO_GROK_MEDIA_TTL_S and ARGUS_ECHO_GROK_MEDIA_MAX_FILES are both 0 or less" in run.stderr


def test_without_a_key_synthesis_is_a_503_naming_the_setting_and_xai_is_not_called(xai, client, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    for path in ("/synthesise", "/synthesise/stream"):
        r = client.post(path, json={"text": "hi"})
        assert r.status_code == 503 and "XAI_API_KEY" in r.json()["error"]
    assert client.get("/speakers").status_code == 503
    assert xai.seen == []


def test_bad_requests_are_refused_before_xai(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "MAX_CHARS", 10)
    assert client.post("/synthesise/stream", json={"text": "x" * 11}).status_code == 413
    assert client.post("/synthesise/stream", json={"text": "hi", "language": "xx"}).status_code == 422
    assert client.post("/synthesise/stream", json={"text": "hi", "speaker": "../keys"}).status_code == 422
    assert client.post("/synthesise/stream", json={"text": ""}).status_code == 422
    assert xai.seen == []


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("en", "en"),
        ("EN_gb", "en"),
        ("pt", "pt-BR"),
        ("pt-pt", "pt-PT"),
        ("es", "es-ES"),
        ("zh-CN", "zh"),
        ("auto", "auto"),
        ("   ", "en"),
        ("", "en"),
    ],
)
def test_languages_map_onto_xais_codes(raw, code):
    assert gs.normalise_language(raw) == code


def test_the_daily_character_budget_stops_synthesis_before_xai(xai, client, monkeypatch):
    # Synthesis is billed per character: past GROK_DAILY_CHARS nothing more is sent that day, whoever asks.
    monkeypatch.setattr(gs, "DAILY_CHARS", 10, raising=False)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise/stream", json={"text": "abcdef"}).status_code == 200
    assert client.post("/synthesise", json={"text": "abcd"}).status_code == 200  # exactly the budget
    assert client.get("/health").json()["daily_chars"] == {"limit": 10, "used": 10}
    sent = len(xai.seen)
    for path in ("/synthesise", "/synthesise/stream"):
        r = client.post(path, json={"text": "a"})
        assert r.status_code == 429 and "GROK_DAILY_CHARS" in r.json()["error"]
        assert 0 < int(r.headers["retry-after"]) <= 86401
    assert len(xai.seen) == sent, "a refused request reached xAI"
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY


def test_processes_sharing_the_data_directory_share_one_budget(xai, client, monkeypatch):
    # The day's count is documented as one total for every process on GROK_DATA_DIR, but each process checked its
    # own copy in memory, read from the file once a day: two of them could each spend the whole budget.
    monkeypatch.setattr(gs, "DAILY_CHARS", 5)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "abc"}).status_code == 200
    day = int(time.time() // 86400)
    gs._write_spent(day, gs._load_spent(day) + 2)  # another process sends two characters
    sent = len(xai.seen)
    r = client.post("/synthesise", json={"text": "a"})
    assert r.status_code == 429 and "5 used" in r.json()["error"]
    assert len(xai.seen) == sent  # refused before xAI
    assert client.get("/health").json()["daily_chars"]["used"] == 5


def test_a_refund_gives_back_from_the_shared_count_not_this_process_copy(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "abc"}).status_code == 200
    day = int(time.time() // 86400)
    gs._write_spent(day, 7)  # another process has sent four more
    gs._refund(3, day)
    assert gs._load_spent(day) == 4  # not 0: the other process's characters stay counted


def test_a_charge_and_a_refund_hold_the_budget_lock(xai, monkeypatch, tmp_path):
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    held = []
    real_flock, real_write = gs.fcntl.flock, gs._write_spent

    def flock(fd, op):
        held.append(("lock", op == gs.fcntl.LOCK_EX))
        return real_flock(fd, op)

    def write(day, chars):
        # A second descriptor on the lock file cannot take it while the charge holds it.
        fd = os.open(tmp_path / "daily-chars" / ".lock", os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                real_flock(fd, gs.fcntl.LOCK_EX | gs.fcntl.LOCK_NB)
        finally:
            os.close(fd)
        held.append(("write", chars))
        return real_write(day, chars)

    monkeypatch.setattr(gs.fcntl, "flock", flock)
    monkeypatch.setattr(gs, "_write_spent", write)
    gs._charge(4)
    gs._refund(1, int(time.time() // 86400))
    assert held == [("lock", True), ("write", 4), ("lock", True), ("write", 3)]
    fd = os.open(tmp_path / "daily-chars" / ".lock", os.O_RDWR)
    try:
        real_flock(fd, gs.fcntl.LOCK_EX | gs.fcntl.LOCK_NB)  # released once the charge is done
    finally:
        os.close(fd)


def test_the_budget_counts_only_what_xai_took_and_starts_again_each_utc_day(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    xai.routes[("POST", "/v1/tts")] = httpx.Response(500)
    for path in ("/synthesise", "/synthesise/stream"):
        assert client.post(path, json={"text": "abcdefgh"}).status_code == 503
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    assert client.post("/synthesise", json={"text": "abcdefgh"}).status_code == 503
    monkeypatch.setenv("XAI_API_KEY", KEY)
    assert gs._spent_today() == 0  # nothing rendered, nothing counted
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "abcdefgh"}).status_code == 200
    assert client.post("/synthesise", json={"text": "abc"}).status_code == 429
    now = gs.time.time()
    monkeypatch.setattr(gs.time, "time", lambda: now + 86400)
    assert client.post("/synthesise", json={"text": "abc"}).status_code == 200
    assert gs._spent_today() == 3


def test_a_200_with_no_audio_gives_the_daily_budget_back(xai, client, monkeypatch):
    # xAI can answer 200 and send no PCM. That rendered nothing, so the characters charged before the call come back
    # and a later utterance of the same size still fits the day's budget.
    monkeypatch.setattr(gs, "DAILY_CHARS", 8)
    xai.routes[("POST", "/v1/tts")] = _tts_ok([])
    text = "abcdefgh"
    buffered = client.post("/synthesise", json={"text": text})
    assert buffered.status_code == 502 and "no audio" in buffered.json()["error"]
    assert client.get("/health").json()["daily_chars"] == {"limit": 8, "used": 0}
    streamed = client.post("/synthesise/stream", json={"text": text})
    assert streamed.status_code == 200 and streamed.content == b""
    assert client.get("/health").json()["daily_chars"]["used"] == 0
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": text}).status_code == 200
    assert client.get("/health").json()["daily_chars"]["used"] == len(text)


async def _cut(parts=()):
    for part in parts:
        yield part
    raise httpx.ReadError("xAI hung up")


@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream"])
@pytest.mark.parametrize(("parts", "used"), [((), 0), ((PCM,), 8)])
def test_a_200_cut_before_any_audio_gives_the_daily_budget_back(xai, monkeypatch, path, parts, used):
    # xAI's failure, not the caller's: with no audio sent it counts as a 200 with none. Audio already sent is kept.
    monkeypatch.setattr(gs, "DAILY_CHARS", 8)
    xai.routes[("POST", "/v1/tts")] = lambda request: httpx.Response(200, content=_cut(parts))
    with contextlib.suppress(Exception):  # the stream aborts after its 200; /synthesise answers an error
        TestClient(gs.app).post(path, json={"text": "abcdefgh"})
    assert len(xai.seen) == 1
    assert gs._spent_today() == used


def test_a_client_that_leaves_before_any_audio_keeps_its_charge(xai, monkeypatch):
    # xAI took the text. A refund here would let a client that always leaves spend past the day's budget.
    monkeypatch.setattr(gs, "DAILY_CHARS", 8)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()

    async def leave():
        response = await gs.synthesise_stream(gs.SynthesiseRequest(text="abcdefgh"))

        async def gone(_message):
            raise OSError("client disconnected")

        with contextlib.suppress(BaseException):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, gone)

    asyncio.run(leave())
    assert gs._spent_today() == 8


def test_a_held_budget_lock_does_not_stall_the_event_loop(xai, tmp_path):
    # Another process sharing GROK_DATA_DIR holds the lock: the charge waits for it, and /health still answers.
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    (tmp_path / "daily-chars").mkdir()
    fd = os.open(tmp_path / "daily-chars" / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    gs.fcntl.flock(fd, gs.fcntl.LOCK_EX)
    released = threading.Event()

    def release():
        released.set()
        os.close(fd)

    timer = threading.Timer(1.5, release)  # so a server that blocks its loop fails here instead of hanging

    async def run():
        transport = httpx.ASGITransport(app=gs.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            timer.start()
            speaking = asyncio.create_task(c.post("/synthesise", json={"text": "hello"}))
            await asyncio.sleep(0.2)
            health = await c.get("/health")
            answered_while_held = not released.is_set()
            return health.status_code, answered_while_held, (await speaking).status_code

    try:
        assert asyncio.run(run()) == (200, True, 200)
    finally:
        timer.join()


@pytest.mark.parametrize("broken", ["unopenable", "symlink", "flock"])
def test_a_budget_lock_that_cannot_be_taken_refuses_synthesis(xai, client, monkeypatch, tmp_path, broken):
    # Only the lock makes read-check-write one step among the processes sharing GROK_DATA_DIR. The lock file can
    # fail on its own while the day's count stays writable, and each process running unlocked would then pass the
    # check on the same count: no lock, no synthesis.
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "abc"}).status_code == 200
    sent = len(xai.seen)
    lock = tmp_path / "daily-chars" / ".lock"
    if broken == "unopenable":
        lock.unlink()
        lock.mkdir()  # os.open(O_RDWR) fails; daily-chars/ itself stays writable
    elif broken == "symlink":
        lock.unlink()
        lock.symlink_to(tmp_path / "elsewhere.lock")
    else:

        def no_lock(fd, op):
            raise OSError("no locks available")

        monkeypatch.setattr(gs.fcntl, "flock", no_lock)
    for path in ("/synthesise", "/synthesise/stream"):
        r = client.post(path, json={"text": "abc"})
        assert r.status_code == 503, (path, r.status_code, r.text)
        assert "GROK_DATA_DIR" in r.json()["error"]
    assert len(xai.seen) == sent, "a request that held no budget lock reached xAI"
    assert not (tmp_path / "elsewhere.lock").exists()
    assert gs._spent_today() == 3
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY


def test_a_refund_that_cannot_take_the_budget_lock_keeps_the_charge(xai, monkeypatch, tmp_path):
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    gs._charge(4)
    writes = []
    monkeypatch.setattr(gs, "_write_spent", lambda day, chars: writes.append(chars))
    lock = tmp_path / "daily-chars" / ".lock"
    lock.unlink()
    lock.mkdir()
    gs._refund(4, int(time.time() // 86400))  # no raise: the caller is already answering xAI's error
    assert writes == [], "a refund was written without the budget lock"
    assert gs._spent_today() == 4


def test_budget_persist_failure_on_charge_returns_503_without_logging_crash(xai, client, monkeypatch):
    # When _write_spent raises OSError during _charge, logger.warning must not raise TypeError
    # from a duplicate event argument; the route must refuse cleanly with 503 before calling xAI.
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()

    def fail_write(_day, _chars):
        raise OSError("disk full")

    monkeypatch.setattr(gs, "_write_spent", fail_write)
    r = client.post("/synthesise", json={"text": "hello"})
    assert r.status_code == 503
    assert "GROK_DATA_DIR" in r.json()["error"]
    assert xai.seen == []


def test_budget_persist_failure_on_refund_keeps_charge_and_returns_upstream_error(xai, client, monkeypatch):
    # When xAI fails after _charge and _refund cannot persist the reduced total, logger.warning
    # must not raise TypeError; the charge is kept and the upstream 503 error is returned cleanly.
    monkeypatch.setattr(gs, "DAILY_CHARS", 10)
    xai.routes[("POST", "/v1/tts")] = httpx.Response(500)
    real_write = gs._write_spent
    calls = 0

    def fail_on_refund(day, chars):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError("read-only filesystem")
        return real_write(day, chars)

    monkeypatch.setattr(gs, "_write_spent", fail_on_refund)
    r = client.post("/synthesise", json={"text": "hello"})
    assert r.status_code == 503
    assert calls == 2
    assert gs._spent_today() == 5


_BUDGET_SCRIPT = """
import httpx, grok_server as gs
from fastapi.testclient import TestClient

calls = []
def xai(request):
    calls.append(request)
    return httpx.Response(200, content=b"\\x00\\x00\\x01\\x00", headers={"content-type": "audio/pcm"})

gs.transport = httpx.MockTransport(xai)
client = TestClient(gs.app)
statuses = [client.post("/synthesise/stream", json={"text": t}).status_code for t in ("abcde", "f", "g")]
print(*statuses, len(calls))
"""


# A phase ("spend" / "again") script. Kept apart from _RESTART_BUDGET_SCRIPT, which takes the utterance from the environment.
_PHASE_RESTART_BUDGET_SCRIPT = """
import sys
import httpx
import grok_server as gs
from fastapi.testclient import TestClient

calls = []
def xai(request):
    calls.append(request)
    return httpx.Response(200, content=b"\\x00\\x00\\x01\\x00", headers={"content-type": "audio/pcm"})

gs.transport = httpx.MockTransport(xai)
client = TestClient(gs.app)
if sys.argv[1] == "spend":
    status = client.post("/synthesise/stream", json={"text": "abcde"}).status_code
    print(status, len(calls))
else:
    used = client.get("/health").json()["daily_chars"]["used"]
    status = client.post("/synthesise/stream", json={"text": "f"}).status_code
    print(status, used, len(calls))
"""


def _run_phased_budget_process(tmp_path, phase: str) -> list[str]:
    env = dict(os.environ, ARGUS_ENV_FILE="off", GROK_DATA_DIR=str(tmp_path), XAI_API_KEY=KEY, GROK_DAILY_CHARS="5")
    out = subprocess.run(
        [sys.executable, "-c", _PHASE_RESTART_BUDGET_SCRIPT, phase],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.splitlines()[-1].split()


def test_a_restart_does_not_reset_the_daily_character_budget(tmp_path):
    # Two processes, one data directory: a restart (the second process) must not spend GROK_DAILY_CHARS again.
    assert _run_phased_budget_process(tmp_path, "spend") == ["200", "1"]
    assert _run_phased_budget_process(tmp_path, "again") == ["429", "5", "0"]


def test_the_budget_is_read_from_the_environment_and_refuses_with_429(tmp_path):
    # In a process of its own, through the setting and the routes only: an engine started with GROK_DAILY_CHARS=5
    # relays five characters, then answers 429 without calling xAI.
    env = dict(os.environ, ARGUS_ENV_FILE="off", GROK_DATA_DIR=str(tmp_path), XAI_API_KEY=KEY, GROK_DAILY_CHARS="5")
    out = subprocess.run(
        [sys.executable, "-c", _BUDGET_SCRIPT],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.splitlines()[-1].split() == ["200", "429", "429", "1"]


_RESTART_BUDGET_SCRIPT = """
import os, httpx, grok_server as gs
from fastapi.testclient import TestClient

calls = []
def xai(request):
    calls.append(request)
    code = int(os.environ["XAI_STATUS"])
    body = b"\\x00\\x00\\x01\\x00" if code == 200 else b""
    return httpx.Response(code, content=body, headers={"content-type": "audio/pcm"})

gs.transport = httpx.MockTransport(xai)
client = TestClient(gs.app)
status = client.post("/synthesise/stream", json={"text": os.environ["SAY"]}).status_code
used = client.get("/health").json()["daily_chars"]["used"]
print(status, used, len(calls))
"""


def _run_budget_process(tmp_path, daily, say, xai_status="200"):
    """One engine process: POST /synthesise/stream, then GET /health, then exit. A new process is a restart."""
    env = dict(
        os.environ,
        ARGUS_ENV_FILE="off",
        GROK_DATA_DIR=str(tmp_path),
        XAI_API_KEY=KEY,
        GROK_DAILY_CHARS=str(daily),
        XAI_STATUS=str(xai_status),
        SAY=say,
    )
    out = subprocess.run(
        [sys.executable, "-c", _RESTART_BUDGET_SCRIPT],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.splitlines()[-1].split()


def test_the_daily_budget_survives_a_restart(tmp_path):
    # The cap is billed spend, so a crash, redeploy or restart must not hand the same UTC day a fresh allowance.
    # Two processes, one GROK_DATA_DIR, through the routes only: the second must still refuse, and must not call xAI.
    assert _run_budget_process(tmp_path, 5, "abcde") == ["200", "5", "1"]
    assert _run_budget_process(tmp_path, 5, "a") == ["429", "5", "0"]


def test_a_refused_utterance_is_not_counted_after_a_restart(tmp_path):
    # A charge xAI never rendered is given back, and that refund has to be the record the next process loads.
    assert _run_budget_process(tmp_path, 5, "abcde", xai_status="500") == ["503", "0", "1"]
    assert _run_budget_process(tmp_path, 5, "abcde") == ["200", "5", "1"]


def test_a_zero_budget_is_no_limit(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "DAILY_CHARS", 0)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "a" * gs.MAX_CHARS}).status_code == 200
    assert client.get("/health").json()["daily_chars"] == {"limit": None, "used": gs.MAX_CHARS}


@pytest.mark.parametrize(
    ("status", "headers", "expected", "retry"),
    [
        (401, {}, 503, None),
        (403, {}, 502, None),
        (404, {}, 422, None),
        (400, {}, 422, None),
        (429, {"retry-after": "7"}, 503, "7"),
        (500, {}, 503, "5"),
    ],
)
def test_upstream_errors_map_to_contract_answers(xai, client, status, headers, expected, retry):
    xai.routes[("POST", "/v1/tts")] = httpx.Response(status, json={"error": "nope"}, headers=headers)
    for path in ("/synthesise", "/synthesise/stream"):
        r = client.post(path, json={"text": "hi"})
        assert r.status_code == expected
        assert r.headers.get("retry-after") == retry
        assert "API key" not in r.text
        assert "nope" not in r.text


# What xAI answers for a key it doesn't know (2026-12-30): a 400, not a 401.
BAD_KEY = {"code": "Client specified an invalid argument", "error": "Incorrect API key provided. You can obtain ..."}


@pytest.mark.parametrize("answer", [(400, BAD_KEY), (401, {"error": "nope"})])
@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream", "/speakers", "/clone-voice"])
def test_a_rejected_key_is_the_operators_503_and_degrades_health(xai, client, monkeypatch, path, answer):
    status, body = answer
    for route in (("POST", "/v1/tts"), ("GET", "/v1/tts/voices"), ("POST", "/v1/custom-voices")):
        xai.routes[route] = httpx.Response(status, json=body)
    if path == "/speakers":
        r = client.get(path)
    elif path == "/clone-voice":
        r = client.post(path, data={"companion_id": "n"}, files={"audio": ("a.wav", b"RIFF", "audio/wav")})
    else:
        r = client.post(path, json={"text": "hi"})
    assert r.status_code == 503 and "XAI_API_KEY" in r.json()["error"]
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert (body["status"], body["model_state"], body["error"]) == ("degraded", "error", "xAI rejected XAI_API_KEY")
    assert KEY not in r.text + health.text
    monkeypatch.setenv("XAI_API_KEY", "rotated-key")  # a refusal says nothing about another key
    assert client.get("/health").json()["status"] == "ok"


def test_a_rejected_key_that_works_again_clears_health(xai, client):
    xai.routes[("POST", "/v1/tts")] = httpx.Response(400, json=BAD_KEY)
    assert client.post("/synthesise", json={"text": "hi"}).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise", json={"text": "hi"}).status_code == 200  # still sent to xAI while degraded
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("error", ["bad text: 'Incorrect API key provided'", {"message": "x"}, None])
def test_any_other_400_is_still_the_callers(xai, client, error):
    xai.routes[("POST", "/v1/tts")] = httpx.Response(400, json={"error": error})
    assert client.post("/synthesise", json={"text": "hi"}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_the_key_is_never_logged_or_returned(xai, client, capsys):
    # xAI echoing the key back in an error body is the worst case; the engine still mustn't print its own header.
    xai.routes[("POST", "/v1/tts")] = httpx.Response(401, json={"error": "invalid key"})
    xai.routes[("GET", "/v1/tts/voices")] = httpx.Response(500, text="boom")
    with structlog.testing.capture_logs() as logs:
        answers = [
            client.post("/synthesise/stream", json={"text": "hi"}).text,
            client.post("/synthesise", json={"text": "hi"}).text,
            client.get("/speakers").text,
            client.get("/health").text,
        ]
    out = capsys.readouterr()
    assert logs  # the failures were logged
    assert KEY not in json.dumps(logs, default=str) + "".join(answers) + out.out + out.err


@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream", "/speakers", "/clone-voice", "/clones/abcdefgh"])
def test_the_key_never_crosses_plain_http(xai, client, monkeypatch, path):
    def call():
        if path == "/speakers":
            return client.get(path)
        if path == "/clone-voice":
            return client.post(path, files={"audio": ("a.wav", b"clip")}, data={"companion_id": "bob"})
        if path.startswith("/clones/"):
            return client.delete(path)
        return client.post(path, json={"text": "hi"})

    monkeypatch.setattr(gs, "API_BASE", "http://xai-proxy:8080/v1")
    r = call()
    assert xai.seen == []  # nothing was sent, so neither was the key
    if path != "/speakers":  # which falls back to the built-in list
        assert r.status_code == 503 and "plain http to xai-proxy:8080" in r.text
    assert KEY not in r.text


def test_health_says_the_key_would_cross_plain_http(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "API_BASE", "http://xai-proxy:8080/v1")
    body = client.get("/health").json()
    assert (body["status"], body["model_state"]) == ("degraded", "error")
    assert "plain http to xai-proxy:8080" in body["error"] and KEY not in json.dumps(body)


@pytest.mark.parametrize(
    ("base", "allowed"),
    [("http://127.0.0.1:8080/v1", ""), ("http://xai-proxy:8080/v1", "xai-proxy:8080"), ("https://xai-proxy/v1", "")],
)
def test_the_key_goes_to_https_loopback_or_a_listed_host(xai, client, monkeypatch, base, allowed):
    monkeypatch.setattr(gs, "API_BASE", base)
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", allowed)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.post("/synthesise/stream", json={"text": "hi"}).status_code == 200
    assert xai.seen[0].headers["authorization"] == f"Bearer {KEY}"


# ── voices ──


def test_speakers_lists_xais_voices_without_loading_anything_and_caches_them(xai, client):
    xai.routes[("GET", "/v1/tts/voices")] = httpx.Response(
        200, json={"voices": [{"voice_id": "eve", "name": "Eve"}, {"voice_id": "rex", "name": "Rex"}]}
    )
    first = client.get("/speakers").json()["speakers"]
    second = client.get("/speakers").json()["speakers"]
    assert [s["name"] for s in first] == ["eve", "rex"] == [s["name"] for s in second]
    assert first[0]["display_name"] == "Eve" and first[0]["default"] is True
    assert len(xai.seen) == 1


def test_speakers_caches_an_empty_voice_list_too(xai, client):
    xai.routes[("GET", "/v1/tts/voices")] = httpx.Response(200, json={"voices": []})
    assert client.get("/speakers").json()["speakers"] == []
    assert client.get("/speakers").json()["speakers"] == []
    assert len(xai.seen) == 1  # an empty but successful answer is cached for VOICES_TTL_S


def test_clones_lists_custom_voices_across_pages(xai, client):
    def page(request):
        if request.url.params.get("pagination_token") == "p2":
            return httpx.Response(200, json={"voices": [{"voice_id": "bbbbbbbb"}], "pagination_token": None})
        return httpx.Response(
            200, json={"voices": [{"voice_id": "aaaaaaaa", "name": "Narrator"}], "pagination_token": "p2"}
        )

    xai.routes[("GET", "/v1/custom-voices")] = page
    clones = client.get("/clones").json()["clones"]
    assert [(c["companion_id"], c["voice_clone_id"], c["name"]) for c in clones] == [
        ("aaaaaaaa", "aaaaaaaa", "Narrator"),
        ("bbbbbbbb", "bbbbbbbb", "bbbbbbbb"),
    ]


def test_clones_refuses_a_list_that_still_has_another_page(xai, client, monkeypatch):
    monkeypatch.setattr(gs, "CLONE_PAGES", 2)
    xai.routes[("GET", "/v1/custom-voices")] = httpx.Response(
        200, json={"voices": [{"voice_id": "aaaaaaaa"}], "pagination_token": "more"}
    )
    r = client.get("/clones")
    assert r.status_code == 502
    assert "incomplete" in r.json()["error"]
    assert "clones" not in r.json()


def test_clone_without_enterprise_is_403_pointing_at_the_console(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(403, json={"error": "enterprise only"})
    r = client.post(
        "/clone-voice", data={"companion_id": "narrator"}, files={"audio": ("a.wav", b"RIFF....", "audio/wav")}
    )
    assert r.status_code == 403
    assert "console" in r.json()["error"] and "voice_clone_id" in r.json()["error"]


def test_clone_with_enterprise_is_201_and_returns_xais_voice_id(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(
        201, json={"voice_id": "nlbqfwie", "name": "Narrator", "language": "en", "created_at": "2026-11-29T00:00:00Z"}
    )
    r = client.post(
        "/clone-voice",
        data={"companion_id": "narrator", "voice_name": "Narrator", "language": "en"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
    )
    assert r.status_code == 201
    body = r.json()
    assert (body["companion_id"], body["voice_clone_id"], body["requested_companion_id"]) == (
        "nlbqfwie",
        "nlbqfwie",
        "narrator",
    )
    sent = xai.seen[0]
    assert b'name="file"; filename="a.wav"' in sent.content and b"Narrator" in sent.content


def test_clone_takes_exactly_one_clip_under_the_cap(xai, client, monkeypatch):
    two = [("audio", ("a.wav", b"x", "audio/wav")), ("audio", ("b.wav", b"y", "audio/wav"))]
    assert client.post("/clone-voice", data={"companion_id": "n"}, files=two).status_code == 422
    monkeypatch.setattr(gs, "MAX_CLIP_BYTES", 4)
    big = {"audio": ("a.wav", b"12345", "audio/wav")}
    assert client.post("/clone-voice", data={"companion_id": "n"}, files=big).status_code == 413
    assert xai.seen == []


def test_delete_clone(xai, client):
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(200, json={"deleted": True})
    assert client.delete("/clones/nlbqfwie").json()["status"] == "deleted"
    assert client.delete("/clones/gone1234").status_code == 404


def test_delete_takes_any_2xx_as_done(xai, client):
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    r = client.delete("/clones/nlbqfwie")
    assert r.status_code == 200 and r.json()["status"] == "deleted"


@pytest.mark.parametrize("path", ["/clone-voice", "/synthesise", "/synthesise/stream"])
def test_a_body_over_the_cap_is_413_before_the_token_check(xai, client, monkeypatch, path):
    # FastAPI reads a body before the token dependency runs: the cap stops it first, declared or streamed.
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "")
    monkeypatch.setenv("GROK_SYNTHESIS_INSECURE", "")
    monkeypatch.setenv("ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef")
    monkeypatch.setattr(gs, "_FORM_SLACK", 0)
    monkeypatch.setattr(gs, "MAX_CLIP_BYTES", 64)
    monkeypatch.setattr(gs, "MAX_CHARS", 8)
    declared = client.post(path, content=b"x" * 65, headers={"Content-Type": "application/json"})
    assert declared.status_code == 413
    streamed = client.post(
        path, content=iter([b"x" * 16] * 10), headers={"Content-Type": "multipart/form-data; boundary=b"}
    )
    assert streamed.status_code == 413
    assert client.post(path, content=b"{}", headers={"Content-Type": "application/json"}).status_code == 401
    assert xai.seen == []


def test_every_route_gives_its_slot_back(xai, client):
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    client.post("/synthesise/stream", json={"text": "a"})
    client.post("/synthesise", json={"text": "a"})
    xai.routes[("POST", "/v1/tts")] = httpx.Response(500)
    client.post("/synthesise/stream", json={"text": "a"})
    client.post("/synthesise", json={"text": "a"})
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY
    assert client.get("/health").json()["busy"] is False


class _TrackedStream(httpx.AsyncByteStream):
    """An xAI response body that records being closed and can fail mid-read."""

    def __init__(self, parts=(PCM,), fail: Exception | None = None):
        self.parts, self.fail, self.closed = list(parts), fail, False

    async def __aiter__(self):
        for p in self.parts:
            yield p
        if self.fail is not None:
            raise self.fail

    async def aclose(self):
        self.closed = True


def test_a_client_gone_before_the_headers_gives_the_slot_and_connection_back(xai):
    # The body generator never starts, so its finally can't be what releases the slot and xAI's response.
    tracked = _TrackedStream()
    xai.routes[("POST", "/v1/tts")] = lambda request: httpx.Response(200, stream=tracked)
    body = json.dumps({"text": "a"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/synthesise/stream",
        "raw_path": b"/synthesise/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    inbox = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return inbox.pop(0) if inbox else {"type": "http.disconnect"}

    async def send(message):
        raise OSError("client went away")

    raised: list[BaseException] = []

    async def run():
        try:
            await gs.app(scope, receive, send)
        except BaseException as exc:  # the app may re-raise the send failure; only what it holds afterwards matters
            raised.append(exc)
        await gs._close_client()

    asyncio.run(run())
    assert all("client went away" in repr(exc) for exc in raised)
    assert len(xai.seen) == 1
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY
    assert tracked.closed


def test_a_failed_read_of_xais_error_body_is_a_contract_error_and_closes_the_response(xai, client):
    tracked = _TrackedStream(parts=(b'{"error": "ov',), fail=httpx.ReadError("connection dropped"))
    xai.routes[("POST", "/v1/tts")] = lambda request: httpx.Response(500, stream=tracked)
    r = client.post("/synthesise", json={"text": "a"})
    assert r.status_code == 502 and "ReadError" in r.json()["error"]
    assert tracked.closed
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY


def test_the_engine_takes_no_gpu_and_registers_with_no_broker():
    # A hosted engine holds no VRAM: no iris resident, no broker registration, no admin lifecycle routes.
    from argus_cortex.gpu import aregistered, coordinator_from_env

    reg_symbols = (aregistered.__name__, coordinator_from_env.__name__)
    gpu_engine = (Path(gs.__file__).resolve().parents[1] / "whisper" / "stt_server.py").read_text()
    assert all(sym in gpu_engine for sym in reg_symbols)

    source = Path(gs.__file__).read_text()
    assert all(sym not in source for sym in reg_symbols) and "/admin/" not in source
    tenant = (Path(gs.__file__).resolve().parents[2] / "gpu-tenant.yaml").read_text()
    assert "argus-echo-grok" not in tenant


def test_requests_share_one_client_and_a_new_key_needs_no_restart(xai, monkeypatch):
    # One pooled client per event loop: connections to xAI (DNS, TLS) are reused, not opened per request. The key is
    # sent per request, so rotating XAI_API_KEY takes effect on the next one.
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    xai.routes[("GET", "/v1/custom-voices")] = httpx.Response(200, json={"voices": [], "pagination_token": None})
    built = []
    real = httpx.AsyncClient

    def counting(*args, **kwargs):
        built.append(kwargs.get("limits"))
        return real(*args, **kwargs)

    monkeypatch.setattr(gs.httpx, "AsyncClient", counting)
    with TestClient(gs.app) as client:  # one event loop for the app's lifetime, as under uvicorn
        assert client.post("/synthesise/stream", json={"text": "a"}).status_code == 200
        assert client.post("/synthesise", json={"text": "b"}).status_code == 200
        monkeypatch.setenv("XAI_API_KEY", "rotated-key")
        assert client.get("/clones").status_code == 200
        shared = gs._http
    assert len(built) == 1 and built[0].keepalive_expiry == gs.KEEPALIVE_S
    assert [r.headers["authorization"] for r in xai.seen] == [f"Bearer {KEY}", f"Bearer {KEY}", "Bearer rotated-key"]
    assert shared.is_closed and gs._http is None  # the lifespan closes the pool on shutdown


def test_a_new_event_loop_gets_a_new_client_even_when_its_id_is_reused(xai, monkeypatch):
    # CPython can give a collected loop's id() to the next loop. Keyed on the id, the cache would hand the new loop
    # a client whose pooled connections belong to the closed one; every id is made equal here to force that case.
    monkeypatch.setattr(gs, "id", lambda _obj: 1, raising=False)

    async def get():
        return gs._client()

    first = asyncio.run(get())
    second = asyncio.run(get())
    assert second is not first


class _IdleSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _IdleStream:
    """A pooled stream shaped like httpcore's: sync ``close``, optional inner stream."""

    def __init__(self, sock: _IdleSocket) -> None:
        self._stream = sock

    def close(self) -> None:
        self._stream.close()


class _IdleConn:
    def __init__(self, stream: _IdleStream) -> None:
        self._network_stream = stream


def test_a_replaced_client_is_closed_when_its_loop_is_already_gone(monkeypatch):
    # asyncio.run closes the loop before the next call, so the old client's aclose() cannot be scheduled on it.
    # Replacing it must still drop the keep-alive pool; GC only warns and leaves the sockets open.
    monkeypatch.setattr(gs, "transport", None)
    sock = _IdleSocket()

    async def open_client():
        return gs._client()

    first = asyncio.run(open_client())
    pool = first._transport._pool
    pool._connections.append(_IdleConn(_IdleStream(sock)))
    try:
        second = asyncio.run(open_client())
        assert second is not first
        assert first.is_closed and sock.closed
    finally:
        asyncio.run(gs._close_client())


def test_a_close_queued_on_a_loop_that_stops_first_is_not_lost(monkeypatch):
    # From another thread aclose() is only queued on the client's loop (call_soon_threadsafe), and the caller is told
    # it was scheduled. A loop that stops before it runs the callback closed nothing, and nothing else did either.
    monkeypatch.setattr(gs, "transport", None)
    sock = _IdleSocket()
    client = httpx.AsyncClient()
    client._transport._pool._connections.append(_IdleConn(_IdleStream(sock)))
    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever)
    thread.start()
    queue_on_loop = other.call_soon_threadsafe
    try:
        # The loop accepts the callback and stops before it gets to it.
        monkeypatch.setattr(other, "call_soon_threadsafe", lambda callback, *args: None)
        assert gs._schedule_aclose(client, other) is True
        assert not client.is_closed
    finally:
        queue_on_loop(other.stop)
        thread.join(5)
        other.close()

    async def open_client():
        return gs._client()

    try:
        asyncio.run(open_client())  # the next use of the pool releases what that loop left behind
        assert client.is_closed and sock.closed
        assert not gs._unstarted_closes
    finally:
        asyncio.run(gs._close_client())


def test_a_close_queued_on_a_running_loop_is_left_to_that_loop(monkeypatch):
    monkeypatch.setattr(gs, "transport", None)
    client = httpx.AsyncClient()
    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever, daemon=True)  # a stuck loop must not hang the run
    dropped: list[httpx.AsyncClient] = []
    real_drop = gs._drop_transport
    monkeypatch.setattr(gs, "_drop_transport", lambda c: dropped.append(c) or real_drop(c))
    thread.start()
    try:
        # thread.start() returns before run_forever() is running, and the reaper takes a loop that is not running
        # yet for one that stopped: it would close the client itself, and every assertion below would still hold.
        for _ in range(500):
            if other.is_running():
                break
            time.sleep(0.01)
        assert other.is_running()
        assert gs._schedule_aclose(client, other) is True
        gs._reap_unstarted_closes()  # the loop is running: the reaper keeps its hands off
        for _ in range(200):
            if client.is_closed:
                break
            time.sleep(0.01)
        assert client.is_closed and not gs._unstarted_closes
        assert dropped == []  # closed by aclose() on its own loop, not by the reaper dropping its transport
    finally:
        # Nothing here may raise: it would replace the failed assertion that got us here.
        if other.is_running():
            with contextlib.suppress(RuntimeError):
                other.call_soon_threadsafe(other.stop)
        thread.join(5)
        if not thread.is_alive():
            other.close()  # raises on a loop that is still running


def test_a_replaced_client_is_closed_when_the_transport_changes(monkeypatch):
    # Same loop, new transport (what a test does when it swaps the fake api.x.ai): the old client is still live,
    # so its aclose() has to be scheduled on this loop rather than overwritten.
    closed: list[bool] = []

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200)

        async def aclose(self) -> None:
            closed.append(True)

    async def run():
        first = gs._client()
        monkeypatch.setattr(gs, "transport", Transport())
        second = gs._client()
        for _ in range(10):
            if first.is_closed:
                break
            await asyncio.sleep(0)
        assert second is not first and first.is_closed and closed == [True]
        await gs._close_client()

    monkeypatch.setattr(gs, "transport", Transport())
    try:
        asyncio.run(run())
    finally:
        if gs._http is not None and not gs._http.is_closed:
            asyncio.run(gs._close_client())


def test_on_close_runs_to_the_end_when_the_request_is_cancelled(xai):
    # A cancelled request (a disconnect, a shutdown) is still cancelled inside the finally: an on_close that awaits
    # must be shielded, or it stops at its first checkpoint and the slot or xAI's response stays held.
    done = []

    async def on_close():
        await anyio.sleep(0)  # a checkpoint, as a real aclose() has
        done.append(True)

    async def body():
        yield b"x"

    async def receive():
        await anyio.sleep_forever()

    async def send(message):
        pass

    async def run():
        response = gs._RelayResponse(body(), on_close=on_close)
        with anyio.CancelScope() as scope:
            scope.cancel()
            await response({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, send)

    asyncio.run(run())
    assert done == [True]


def test_a_stream_xai_cuts_after_the_200_is_aborted_not_ended_cleanly(xai):
    # The 200 is out, so the only signal left is the transport: the app raises, the server closes the connection
    # without the chunked body's terminator, and the client can't take truncated audio for a complete stream.
    tracked = _TrackedStream(parts=(PCM,), fail=httpx.ReadError("connection dropped"))
    xai.routes[("POST", "/v1/tts")] = lambda request: httpx.Response(200, stream=tracked)
    body = json.dumps({"text": "a"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/synthesise/stream",
        "raw_path": b"/synthesise/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    inbox = [{"type": "http.request", "body": body, "more_body": False}]
    sent: list[dict] = []
    raised: list[BaseException] = []

    async def receive():
        if inbox:
            return inbox.pop(0)
        await anyio.sleep_forever()

    async def send(message):
        sent.append(message)

    async def run():
        try:
            await gs.app(scope, receive, send)
        except Exception as exc:
            raised.append(exc)
        await gs._close_client()

    asyncio.run(run())
    assert sent[0]["status"] == 200
    bodies = [m for m in sent if m["type"] == "http.response.body"]
    assert b"".join(m["body"] for m in bodies) and all(m.get("more_body") for m in bodies)  # audio, then no end
    assert len(raised) == 1 and "StreamAborted" in repr(raised[0])
    assert gs._active == 0 and gs._slots._value == gs.CONCURRENCY
    assert tracked.closed


def test_an_owned_voice_answers_404_to_another_consumer_on_delete(xai, client, monkeypatch):
    # A voice made through /clone-voice is its creator's: another consumer's token must not delete it (#141).
    mask, composer = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{mask}, agent-composer:{composer}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    xai.routes[("DELETE", "/v1/custom-voices/console1")] = httpx.Response(204)
    r = client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {mask}"},
    )
    assert r.status_code == 201
    other = client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {composer}"})
    assert other.status_code == 404
    assert not any(req.method == "DELETE" for req in xai.seen)
    assert client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {mask}"}).status_code == 200
    # Deleted: the owner record goes with it.
    assert "nlbqfwie" not in gs._read_owners()


def test_a_voice_with_no_recorded_owner_is_deleted_by_no_consumers_token(xai, client, monkeypatch):
    # No record is not "anyone's". The voice may be console-made, another engine's on the same key, or one whose
    # owner write failed; and owners.json may simply be lost. xAI's delete cannot be undone, so every named
    # consumer gets the 404 another consumer's voice gets, and xAI is not called.
    mask, composer = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{mask}, agent-composer:{composer}")
    xai.routes[("DELETE", "/v1/custom-voices/console1")] = httpx.Response(204)
    for token in (mask, composer):
        r = client.delete("/clones/console1", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 404, r.text
        assert r.json()["error"] == "voice 'console1' not found"
    assert xai.seen == []
    # An operator who wants a consumer to manage it records the owner; then only that consumer deletes it.
    gs._write_owners({"console1": "argus-mask"})
    assert client.delete("/clones/console1", headers={"Authorization": f"Bearer {composer}"}).status_code == 404
    assert client.delete("/clones/console1", headers={"Authorization": f"Bearer {mask}"}).status_code == 200
    assert gs._read_owners() == {}


def test_lost_owner_records_do_not_open_every_voice_to_every_consumer(xai, client, monkeypatch):
    mask, composer = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{mask}, agent-composer:{composer}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    r = client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {mask}"},
    )
    assert r.status_code == 201
    (gs.DATA_DIR / "owners.json").unlink()  # GROK_DATA_DIR was not on a volume, or the file was removed
    assert client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {composer}"}).status_code == 404
    assert not any(req.method == "DELETE" for req in xai.seen)


def test_a_voice_left_at_xai_by_a_failed_owner_write_is_not_open_to_other_consumers(xai, client, monkeypatch):
    # /clone-voice could not record the owner, and its own clean-up delete failed too: the voice stays at xAI with
    # no record. That failure path must not make a voice any consumer can delete.
    composer = "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{MASK_TOKEN}, agent-composer:{composer}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(500)
    real_write = gs._write_owners

    def broken_write(owners):
        raise OSError("disk full")

    monkeypatch.setattr(gs, "_write_owners", broken_write)
    r = _clone_as_mask(client)
    assert r.status_code == 500 and "in the xAI console" in r.json()["error"], r.text
    monkeypatch.setattr(gs, "_write_owners", real_write)
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    sent = len(xai.seen)
    assert client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {composer}"}).status_code == 404
    assert len(xai.seen) == sent


def test_the_anonymous_development_caller_still_deletes_a_voice_with_no_owner(xai, client):
    # ECHO_CLONE_INSECURE on loopback (conftest) names no consumer, so nothing separates one caller from another.
    xai.routes[("DELETE", "/v1/custom-voices/console1")] = httpx.Response(204)
    assert client.delete("/clones/console1").status_code == 200


def test_a_failed_owners_write_after_the_upstream_delete_is_cleared_on_retry(xai, client, monkeypatch):
    # The voice went at xAI but the owners write raised: the retry meets xAI's 404 and must still clear the record.
    mask = "mask-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{mask}")
    gs._write_owners({"nlbqfwie": "argus-mask"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    real_write = gs._write_owners

    def broken_write(owners):
        raise OSError("disk full")

    monkeypatch.setattr(gs, "_write_owners", broken_write)
    auth = {"Authorization": f"Bearer {mask}"}
    assert client.delete("/clones/nlbqfwie", headers=auth).status_code == 500
    assert gs._read_owners() == {"nlbqfwie": "argus-mask"}
    monkeypatch.setattr(gs, "_write_owners", real_write)
    del xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")]  # gone at xAI now: it answers 404
    retry = client.delete("/clones/nlbqfwie", headers=auth)
    assert retry.status_code == 200 and retry.json()["status"] == "deleted"
    assert gs._read_owners() == {}
    # A voice nobody recorded is still a 404 when xAI has no such voice.
    assert client.delete("/clones/gone1234", headers=auth).status_code == 404


MASK_TOKEN = "mask-token-0123456789abcdef"


def _clone_as_mask(client):
    return client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {MASK_TOKEN}"},
    )


@pytest.mark.parametrize(("status", "says"), [(204, "was deleted"), (404, "was deleted"), (500, "'nlbqfwie'")])
def test_a_voice_whose_owner_cannot_be_recorded_is_deleted_at_xai(xai, client, monkeypatch, status, says):
    # xAI has made the voice when the owners write fails. Left there it is billable and no consumer's token can
    # delete it; a delete that fails too names the voice so the operator can remove it in the console.
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{MASK_TOKEN}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(status)

    def broken_write(owners):
        raise OSError("disk full")

    monkeypatch.setattr(gs, "_write_owners", broken_write)
    r = _clone_as_mask(client)
    assert r.status_code == 500 and says in r.json()["error"], r.text
    assert [req.url.path for req in xai.seen if req.method == "DELETE"] == ["/v1/custom-voices/nlbqfwie"]


def test_unreadable_owner_records_refuse_a_clone_before_xai_makes_the_voice(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{MASK_TOKEN}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    gs.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (gs.DATA_DIR / "owners.json").write_text("{not json")
    assert _clone_as_mask(client).status_code == 500
    assert not xai.seen


def test_an_id_recorded_as_another_consumers_is_a_409_and_not_deleted(xai, client, monkeypatch):
    # The record says the voice is theirs: deleting it here could destroy another consumer's voice.
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{MASK_TOKEN}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    gs._write_owners({"nlbqfwie": "agent-composer"})
    assert _clone_as_mask(client).status_code == 409
    assert not any(req.method == "DELETE" for req in xai.seen)
    assert gs._read_owners() == {"nlbqfwie": "agent-composer"}


@pytest.mark.parametrize("bad", [None, 7, {"consumer": "argus-mask"}])
def test_a_malformed_owner_record_refuses_delete_and_xai_is_not_called(xai, client, monkeypatch, bad):
    # A tampered entry must not make its voice look unowned: that would let any consumer delete it.
    composer = "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"agent-composer:{composer}")
    gs.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (gs.DATA_DIR / "owners.json").write_text(json.dumps({"nlbqfwie": bad}))
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    r = client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {composer}"})
    assert r.status_code == 500
    assert not any(req.method == "DELETE" for req in xai.seen)


def test_concurrent_owner_writes_keep_a_readable_map(monkeypatch, tmp_path):
    """Overlapping _write_owners calls must not share one temp file: a mixed or missing owners.json would drop the
    records DELETE /clones/{id} uses to refuse another consumer. Only the outcome is checked, so a writer that
    serializes its writes passes as one with a temp file per call does."""
    import threading
    import time

    monkeypatch.setattr(gs, "DATA_DIR", tmp_path)
    real_replace = Path.replace

    def slow_replace(self, target):
        time.sleep(0.02)  # widen the window between writing the temp file and renaming it; nothing waits on it
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", slow_replace)
    maps = [{f"voice-{n}": f"consumer-{n}", "pad": "x" * (n * 512)} for n in range(8)]
    errors: list[BaseException] = []
    start = threading.Event()

    def write(owners):
        start.wait(5)
        try:
            gs._write_owners(owners)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(owners,)) for owners in maps]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=20)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    stored = json.loads((tmp_path / "owners.json").read_text())
    assert stored in maps  # one writer's whole map, never a mix of two
    assert gs._read_owners() == stored
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "owners.json"]
    assert leftovers == []


def test_clone_refuses_to_reassign_a_voice_owned_by_another_consumer(xai, client, monkeypatch):
    # If xAI returns a voice_id already owned by another consumer, /clone-voice must answer 409 and keep the owner.
    mask, composer = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
    monkeypatch.setenv("ECHO_CLONE_TOKENS", f"argus-mask:{mask}, agent-composer:{composer}")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json={"voice_id": "nlbqfwie", "name": "N"})
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    first = client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {mask}"},
    )
    assert first.status_code == 201
    assert gs._read_owners()["nlbqfwie"] == "argus-mask"

    # A different consumer getting the same voice_id back is refused with 409 and does not take ownership.
    conflict = client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {composer}"},
    )
    assert conflict.status_code == 409
    assert "argus-mask" not in conflict.text
    assert gs._read_owners()["nlbqfwie"] == "argus-mask"
    assert client.delete("/clones/nlbqfwie", headers={"Authorization": f"Bearer {composer}"}).status_code == 404

    # The existing owner can still re-bind the voice_id.
    same = client.post(
        "/clone-voice",
        data={"companion_id": "narrator"},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers={"Authorization": f"Bearer {mask}"},
    )
    assert same.status_code == 201
    assert gs._read_owners()["nlbqfwie"] == "argus-mask"


# ── voice ids and stored media names ─────────────────────────────────────────
# Attack strings the unanchored patterns would accept as a prefix. fullmatch already
# rejects them; match/search must too, and none of them may reach xAI or the filesystem.

_ATTACK_VOICE_IDS = ("abc/../../x", "abc?x=1", "abc\n")
_MEDIA_STEM = "ab" * 16 + ".wav"  # 32 hex chars + .wav


def test_voice_id_regex_rejects_a_prefix_of_an_attack():
    for voice_id in _ATTACK_VOICE_IDS:
        assert gs._VOICE_ID_RE.fullmatch(voice_id) is None
        assert gs._VOICE_ID_RE.match(voice_id) is None, voice_id
        assert gs._VOICE_ID_RE.search(voice_id) is None, voice_id
    assert gs._VOICE_ID_RE.fullmatch("eve")
    assert gs._VOICE_ID_RE.fullmatch("nlbqfwie")
    assert gs._VOICE_ID_RE.fullmatch("a" * 64)


def test_media_name_regex_rejects_a_prefix_of_an_attack():
    attacks = (_MEDIA_STEM + "/../../etc/passwd", _MEDIA_STEM + ".bak", _MEDIA_STEM + "\n")
    for name in attacks:
        assert gs._MEDIA_NAME_RE.fullmatch(name) is None
        assert gs._MEDIA_NAME_RE.match(name) is None, name
        assert gs._MEDIA_NAME_RE.search(name) is None, name
    assert gs._MEDIA_NAME_RE.fullmatch(_MEDIA_STEM)


def test_attack_voice_ids_are_rejected_before_xai(xai, client):
    for voice_id in _ATTACK_VOICE_IDS:
        deleted = client.delete("/clones/" + quote(voice_id, safe=""))
        assert 400 <= deleted.status_code < 500, (voice_id, deleted.status_code, deleted.text)
        cloned = client.post(
            "/clone-voice",
            data={"companion_id": voice_id},
            files={"audio": ("a.wav", b"RIFF", "audio/wav")},
        )
        assert cloned.status_code == 422, (voice_id, cloned.status_code, cloned.text)
        for field in ("speaker", "voice_clone_id"):
            for path in ("/synthesise", "/synthesise/stream"):
                before = len(xai.seen)
                spoken = client.post(path, json={"text": "hi", field: voice_id})
                # An unknown voice is also 422, so the status alone does not prove xAI was not called.
                assert spoken.status_code == 422, (path, field, voice_id, spoken.status_code, spoken.text)
                assert len(xai.seen) == before, (path, field, voice_id)
    assert xai.seen == []


def test_a_valid_voice_id_is_still_deleted_and_spoken(xai, client):
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    xai.routes[("POST", "/v1/tts")] = _tts_ok()
    assert client.delete("/clones/nlbqfwie").status_code == 200
    assert xai.seen[0].url.raw_path == b"/v1/custom-voices/nlbqfwie"
    spoken = client.post("/synthesise", json={"text": "hi", "speaker": "eve"})
    assert spoken.status_code == 200
    assert xai.bodies("/v1/tts")[-1]["voice_id"] == "eve"


def test_custom_voice_path_rejects_dot_segments_before_quoting():
    # quote(safe="") leaves ".". DELETE /clones/{voice_id} forwards that id into
    # _custom_voice_path; httpx would then remove "." / ".." and send the key elsewhere.
    for voice_id in ("", ".", ".."):
        with pytest.raises(gs.ApiError) as caught:
            gs._custom_voice_path(voice_id)
        assert caught.value.status == 422, voice_id
    assert gs._custom_voice_path("nlbqfwie") == "/custom-voices/nlbqfwie"
    assert gs._custom_voice_path("eve") == "/custom-voices/eve"


def test_delete_quotes_a_voice_id_before_it_can_retarget_xai(xai, monkeypatch):
    # Validation already blocks these. With that check forced open, the path must still be quoted:
    # an unquoted slash collapses to another xAI path, and an unquoted `?` becomes the query string.
    # re.Pattern.fullmatch is read-only, so the whole pattern object is replaced.
    class _AcceptAny:
        @staticmethod
        def fullmatch(_value: str) -> object:
            return object()

    monkeypatch.setattr(gs, "_VOICE_ID_RE", _AcceptAny())
    for voice_id in _ATTACK_VOICE_IDS:
        xai.seen.clear()
        with pytest.raises(gs.ApiError):
            asyncio.run(gs.delete_clone(voice_id, consumer=None))
        assert xai.seen, voice_id
        request = xai.seen[0]
        assert request.url.raw_path == b"/v1/custom-voices/" + quote(voice_id, safe="").encode(), request.url.raw_path
        assert request.url.query == b""


def test_attack_media_keys_are_not_read(xai, client, tmp_path):
    assert tmp_path == gs.DATA_DIR
    (tmp_path / _MEDIA_STEM).write_bytes(b"RIFF-OK")
    (tmp_path / (_MEDIA_STEM + ".bak")).write_bytes(b"BAK-SECRET")
    (tmp_path / (_MEDIA_STEM + "\n")).write_bytes(b"NL-SECRET")
    etc_dir = tmp_path.parent / "etc"
    etc_dir.mkdir(exist_ok=True)
    sentinel = etc_dir / "passwd"
    sentinel.write_bytes(b"PASSWD-SECRET")
    try:
        assert client.get("/media/" + _MEDIA_STEM).content == b"RIFF-OK"
        traversal = _MEDIA_STEM + "/../../etc/passwd"
        # _MEDIA_STEM is a file, so the OS answers ENOTDIR for the key above: only a handler that resolves the path
        # itself could follow it. This one the filesystem follows to the sentinel as it stands, so a handler that
        # opened DATA_DIR / key with no check would serve it.
        live_traversal = "../etc/passwd"
        assert (gs.DATA_DIR / live_traversal).read_bytes() == b"PASSWD-SECRET"
        keys = (traversal, live_traversal, _MEDIA_STEM + ".bak", _MEDIA_STEM + "\n")
        for key in keys:
            response = client.get("/media/" + quote(key, safe=""))
            assert 400 <= response.status_code < 500, (key, response.status_code, response.text)
            assert b"BAK-SECRET" not in response.content
            assert b"NL-SECRET" not in response.content
            assert b"PASSWD-SECRET" not in response.content

        async def _raw_asgi(path: str, raw_path: bytes) -> tuple[int, bytes]:
            sent: list[dict] = []
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": path,
                "raw_path": raw_path,
                "root_path": "",
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 1),
                "server": ("testserver", 80),
            }

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                sent.append(message)

            await gs.app(scope, receive, send)
            body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
            return sent[0]["status"], body

        # ASGI requires scope["path"] to be percent-decoded while raw_path holds the wire bytes.
        for key in (traversal, live_traversal):
            raw_traversal = ("/media/" + quote(key, safe="").replace(".", "%2E")).encode("ascii")
            status, body = asyncio.run(_raw_asgi("/media/" + key, raw_traversal))
            assert status == 404, key
            assert b"PASSWD-SECRET" not in body

        # A decoded single-segment dot-segment reaches media() itself and must be refused by the handler.
        status, body = asyncio.run(_raw_asgi("/media/..", b"/media/%2E%2E"))
        assert status == 404
        assert json.loads(body) == {"error": "not found"}

        # Exercise media() directly with each decoded traversal; live_traversal is the one the OS follows to the sentinel.
        for key in (traversal, live_traversal):
            direct = asyncio.run(gs.media(key))
            assert direct.status_code == 404, key
            assert json.loads(direct.body) == {"error": "not found"}
            assert b"PASSWD-SECRET" not in direct.body
            assert b"BAK-SECRET" not in direct.body
            assert b"NL-SECRET" not in direct.body
        assert xai.seen == []
    finally:
        sentinel.unlink(missing_ok=True)


def test_media_does_not_follow_a_symlink_outside_the_media_dir(xai, client, tmp_path):
    secret = tmp_path.parent / f"linked-{tmp_path.name}.txt"
    secret.write_bytes(b"LINK-SECRET")
    link = tmp_path / ("cd" * 16 + ".wav")
    link.symlink_to(secret)
    response = client.get("/media/" + link.name)
    assert response.status_code == 404
    assert b"LINK-SECRET" not in response.content


def test_media_does_not_open_a_resolved_path_outside_the_media_dir(xai, client, tmp_path, monkeypatch):
    secret = tmp_path.parent / f"outside-{tmp_path.name}.txt"
    secret.write_bytes(b"OUTSIDE-SECRET")
    monkeypatch.setattr(gs, "safe_join", lambda *_args, **_kwargs: secret)
    response = client.get("/media/" + _MEDIA_STEM)
    assert response.status_code == 404
    assert b"OUTSIDE-SECRET" not in response.content
    assert secret.read_bytes() == b"OUTSIDE-SECRET"


def test_store_wav_refuses_path_traversal_and_unsafe_names(xai, tmp_path):
    assert tmp_path == gs.DATA_DIR
    escaped = tmp_path.parent / f"escape-{tmp_path.name}.wav"
    for bad in (f"../{escaped.name}", "sub/nested.wav", "../.part", "not-hex.wav", _MEDIA_STEM + "\n"):
        with pytest.raises(gs.PathRefused):
            gs._store_wav(bad, b"\x00\x00")
    assert not escaped.exists()
    gs._store_wav(_MEDIA_STEM, b"\x00\x00")
    assert (tmp_path / _MEDIA_STEM).is_file()
    assert not (tmp_path / f".{_MEDIA_STEM}.part").exists()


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
    cap = gs.BodyCap(app, path_caps=gs._BODY_CAPS, methods=("POST",), error_key="error")
    asyncio.run(cap(scope, None, send))
    assert sent[0]["status"] == 400
    assert (b"connection", b"close") in sent[0]["headers"]
