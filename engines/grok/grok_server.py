"""
argus-echo's hosted text-to-speech engine: Grok Voice (xAI's ``/v1/tts``) behind the ``tts`` contract, FastAPI, port 8031.

Serves the ``tts`` contract (docs/api.md) by calling xAI. Nothing runs locally: no model, no GPU, no iris lease.

Synthesis and the clone routes (POST, DELETE) need a consumer's bearer token (ARGUS_ECHO_CLONE_TOKENS): xAI bills each call.

  POST   /synthesise          — xAI renders the utterance; stored as a WAV under GROK_DATA_DIR, served at /media/{name}
  POST   /synthesise/stream   — xAI's PCM (s16le) relayed as the contract's 24 kHz mono pcm_f32le, as it arrives
  GET    /speakers            — xAI's built-in voices (GET /v1/tts/voices), cached GROK_VOICES_TTL_S
  GET    /clones              — the team's custom voices (GET /v1/custom-voices), console-created ones included
  POST   /clone-voice         — POST /v1/custom-voices (one clip, at most 120 s). xAI gates it to Enterprise teams:
                                anything else is a 403 that says to create the voice in the xAI console
  DELETE /clones/{voice_id}   — DELETE /v1/custom-voices/{voice_id}; 404 to all but the consumer that made it
                                (owners in GROK_DATA_DIR/owners.json)
  GET    /media/{name}        — a WAV /synthesise stored
  GET    /health              — argus-cortex ResidentHealth + ServiceHealth, capabilities ["tts"]

No /admin routes: there is nothing to unload, evict or wake. /health reports ``model_state: "cpu"`` (ready, holding no
GPU memory) while XAI_API_KEY is set and ``"error"`` (status degraded, still 200) while it is not; it never calls xAI.
A request made without a key is a 503 that names the missing setting, never a silent skip.

xAI assigns a custom voice its own id (8 lowercase characters), so a clone's ``companion_id`` is xAI's ``voice_id``:
/clone-voice answers with it, /clones lists it as both ``companion_id`` and ``voice_clone_id``, and a synthesis
request passes it as ``voice_clone_id``. The ``companion_id`` sent to /clone-voice becomes the voice's name.

The API key is sent only to GROK_API_BASE, in the Authorization header, and never logged or echoed: errors carry
xAI's status and a truncated message body, never request headers.

Env vars:
  XAI_API_KEY             — the xAI API key (required to serve; read per request, so a restart picks up a new one)
  ARGUS_ECHO_CLONE_TOKENS — `consumer:token` pairs. Synthesis and the clone routes need one as a bearer token;
                            with none set they are closed (503) unless an opt-out below opens them (local development,
                            loopback bind only)
  ARGUS_ECHO_CLONE_INSECURE — "1" opens the clone routes while no token is set; never synthesis
  ARGUS_ECHO_GROK_SYNTHESIS_INSECURE — "1" opens /synthesise and /synthesise/stream while no token
                            is set (xAI bills each call)
  GROK_API_BASE           — default https://api.x.ai/v1
  GROK_DEFAULT_VOICE      — voice used when a request names none (default eve)
  GROK_MAX_CHARS          — longest `text` accepted (default 5000; xAI's own cap is 60000). Caps the bill per request
  GROK_DAILY_CHARS        — most characters sent to xAI per UTC day, one total shared by every consumer (not per
                            caller) and by every process that shares GROK_DATA_DIR; past it synthesis is 429 until
                            midnight UTC (default 250000, about $3.75 a day; 0 means no limit). Stored under
                            GROK_DATA_DIR, keyed by the UTC date, so a restart does not clear it
  GROK_MAX_AUDIO_S        — most audio /synthesise buffers from xAI before it gives up with 502 (default 1800)
  GROK_TIMEOUT_S          — seconds for one xAI call (default 120)
  GROK_KEEPALIVE_S        — seconds an idle connection to xAI is kept for the next request (default 300)
  GROK_CONCURRENCY        — xAI calls in flight at once (default 8; xAI allows 50 requests/s per team)
  GROK_QUEUE_TIMEOUT_S    — how long a request waits for a slot before 503 (default 30)
  GROK_TEXT_NORMALIZATION — "1" asks xAI to speak numbers and abbreviations as words by default (default 0)
  GROK_STREAM_LATENCY     — xAI's optimize_streaming_latency for /synthesise/stream, 0-2 (default 1)
  GROK_VOICES_TTL_S       — seconds the built-in voice list is cached (default 3600)
  GROK_MAX_CLIP_MB        — /clone-voice upload cap (default 25)
  ARGUS_ECHO_REQUIRE_CONSENT — "1" refuses /clone-voice without a consent_id (default off)
  GROK_DATA_DIR           — where /synthesise keeps WAVs, owners.json and consent.json (default ./grok-data)
  GROK_PUBLIC_URL         — base of the audio_url /synthesise returns (default http://localhost:8145)
  GROK_MEDIA_TTL_S        — seconds a stored WAV is kept (default 86400; 0 keeps them)
  GROK_MEDIA_MAX_FILES    — most WAVs kept, oldest removed first (default 500; 0 means no limit).
                            Not both 0: the engine then refuses to start
  ECHO_VERSION / ECHO_REVISION — the image's release and git revision (build args), reported in /health as ``image``
"""

from __future__ import annotations

import asyncio
import fcntl
import functools
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
import httpx
import numpy as np
import structlog
from argus_cortex import settings as suite_settings
from argus_cortex.auth import check_bearer
from argus_cortex.fs import PathRefused, safe_join, safe_name
from argus_cortex.limits import TooLarge, read_upload
from argus_cortex.net import is_loopback_host
from argus_cortex.service import DependencyCheck, install_health
from declared import API_TOKEN, CLONE_INSECURE, CLONE_TOKENS, REQUIRE_CONSENT, SYNTHESIS_INSECURE
from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import HTTPConnection

logger = structlog.get_logger()

# Shared values (XAI_API_KEY among them) may live in argus-cortex's suite file; copy the ones the environment lacks.
suite_settings.apply()


def _env_float(name: str, default: float) -> float:
    """The setting *name* as a finite float, read as ``suite_settings.get_int`` reads an int: *default* when it is
    unset or blank (``GROK_TIMEOUT_S=`` in an env file), and *default* with a warning naming the variable (never the
    value) when it is not a finite number, instead of crashing the import."""
    raw = suite_settings.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        logger.warning("setting_not_a_number", setting=name, default=default)
        return default
    return value


API_BASE = os.getenv("GROK_API_BASE", "https://api.x.ai/v1").rstrip("/")
DEFAULT_VOICE = os.getenv("GROK_DEFAULT_VOICE", "eve").strip() or "eve"
MAX_CHARS = suite_settings.get_int("GROK_MAX_CHARS", 5000)
DAILY_CHARS = max(0, suite_settings.get_int("GROK_DAILY_CHARS", 250_000))  # 0: no limit
TIMEOUT_S = _env_float("GROK_TIMEOUT_S", 120)
KEEPALIVE_S = _env_float("GROK_KEEPALIVE_S", 300)
CONCURRENCY = max(1, suite_settings.get_int("GROK_CONCURRENCY", 8))
QUEUE_TIMEOUT_S = _env_float("GROK_QUEUE_TIMEOUT_S", 30)
TEXT_NORMALIZATION = os.getenv("GROK_TEXT_NORMALIZATION", "0") == "1"
STREAM_LATENCY = min(2, max(0, suite_settings.get_int("GROK_STREAM_LATENCY", 1)))  # in xAI's range, 0-2
VOICES_TTL_S = _env_float("GROK_VOICES_TTL_S", 3600)
MAX_CLIP_BYTES = int(_env_float("GROK_MAX_CLIP_MB", 25) * 1024 * 1024)
DATA_DIR = Path(os.getenv("GROK_DATA_DIR", os.path.join(os.getcwd(), "grok-data"))).resolve()
PUBLIC_URL = os.getenv("GROK_PUBLIC_URL", "http://localhost:8145").strip().rstrip("/")
MEDIA_TTL_S = _env_float("GROK_MEDIA_TTL_S", 86400)
MEDIA_MAX_FILES = suite_settings.get_int("GROK_MEDIA_MAX_FILES", 500)
if MEDIA_TTL_S <= 0 and MEDIA_MAX_FILES <= 0:
    # Nothing would ever delete a WAV, so any caller who may synthesise could fill the volume, and a full volume stops
    # the daily count (and with it all synthesis) too.
    raise RuntimeError(
        "GROK_MEDIA_TTL_S and GROK_MEDIA_MAX_FILES are both 0 or less, so stored WAVs would grow until the volume fills; "
        "set at least one of them above 0"
    )
ECHO_VERSION: str | None = os.getenv("ECHO_VERSION", "").strip() or None
ECHO_REVISION: str | None = os.getenv("ECHO_REVISION", "").strip() or None

CAPABILITIES = ["tts"]
SAMPLE_RATE = 24000  # the contract's stream rate; xAI renders at it, so nothing is resampled
# /synthesise holds the whole reply in memory to write a WAV: bound it (int16 mono), as CONCURRENCY multiplies it.
MAX_PCM_BYTES = int(_env_float("GROK_MAX_AUDIO_S", 1800) * SAMPLE_RATE * 2)
SPEED_MIN, SPEED_MAX = 0.7, 1.5  # xAI's range, and the tts contract's
STREAM_LATENCY_MIN, STREAM_LATENCY_MAX = 0, 2  # xAI's range: 0 best quality, 2 fastest first audio
CLONE_PAGES = 20  # at most this many /v1/custom-voices pages (xAI caps a team at 30 voices by default)

# xAI's languages (docs.x.ai, Text to Speech), keyed by lowercase code. A bare code xAI only knows by region maps to
# one region; a regional code xAI lacks falls back to its base (en-US -> en).
LANGUAGES = {
    code.lower(): code
    for code in (
        [
            "en",
            "ar-EG",
            "ar-SA",
            "ar-AE",
            "bn",
            "zh",
            "fr",
            "de",
            "hi",
            "id",
            "it",
            "ja",
            "ko",
            "pt-BR",
            "pt-PT",
            "ru",
            "es-MX",
            "es-ES",
            "tr",
            "vi",
            "auto",
        ]
    )
}
BARE_REGION = {"ar": "ar-SA", "pt": "pt-BR", "es": "es-ES"}
# The optional /synthesise fields Grok applies, listed in /health as `honoured_fields`; it accepts and ignores the
# contract's others (voice_description, instruction, emotion, device, and seed: xAI has none).
HONOURED_FIELDS = [
    "voice_clone_id",
    "speaker",
    "language",
    "speed",
    "text_normalization",
    "replace",
    "optimize_streaming_latency",
]

# A voice id the engine forwards into an xAI URL or body: xAI's ids are 8 lowercase characters, its built-in names
# are words; nothing outside this reaches xAI. `\A`/`\Z` (not `$`, which allows a trailing newline) so match,
# search and fullmatch all require the whole string. Callers use fullmatch as well.
_VOICE_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
# A WAV this engine stored (uuid4().hex + ".wav"). Same anchors; the handler also confines the resolved path.
_MEDIA_NAME_RE = re.compile(r"\A[0-9a-f]{32}\.wav\Z")


class LanguageError(ValueError):
    pass


def normalise_language(raw: str | None) -> str:
    """``en-US`` -> ``en``; ``pt`` -> ``pt-BR``; ``auto`` stays. Raises LanguageError for one xAI can't speak."""
    code = (raw or "").strip().lower().replace("_", "-") or "en"
    if code in LANGUAGES:
        return LANGUAGES[code]
    base = code.split("-")[0]
    if base in LANGUAGES:
        return LANGUAGES[base]
    if base in BARE_REGION:
        return BARE_REGION[base]
    raise LanguageError(
        f"language {(raw or '').strip()[:16]!r} is not one Grok Voice speaks "
        f"({', '.join(v for v in LANGUAGES.values() if v != 'auto')}, or auto)"
    )


class SynthesiseRequest(BaseModel):
    """The contract's body (docs/api.md). Fields for other engines are accepted and ignored; Grok's own extras are
    ``text_normalization``, ``replace`` (pronunciations) and ``optimize_streaming_latency``."""

    model_config = ConfigDict(extra="allow")

    text: str = Field(min_length=1)
    voice_clone_id: str | None = None
    speaker: str | None = None
    language: str = "en"
    speed: float | None = None
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    text_normalization: bool | None = None
    replace: dict[str, str] | None = None
    # Clamped, not refused, as on every engine (see _stream_latency); no ge/le here, so a value outside xAI's range is
    # clamped rather than a 422.
    optimize_streaming_latency: int | None = None


# ── xAI client ────────────────────────────────────────────────────────────────

#: The transport the xAI client uses; tests set a MockTransport (a fake api.x.ai).
transport: httpx.AsyncBaseTransport | None = None


class ApiError(Exception):
    """An answer for the caller: *status* and a message, never the key."""

    def __init__(self, status: int, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.retry_after = status, message, retry_after


class StreamAborted(RuntimeError):
    """A /synthesise/stream body that ended before the utterance was complete."""


def _api_key() -> str:
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise ApiError(503, "XAI_API_KEY is not set on this engine: it is required to call Grok Voice")
    return key


def _auth() -> dict[str, str]:
    """The Authorization header, read per request so a new key needs no restart. 503 when unset."""
    return {"Authorization": f"Bearer {_api_key()}"}


_http: httpx.AsyncClient | None = None
_http_loop: asyncio.AbstractEventLoop | None = None
_http_transport: Any = None
# aclose() tasks for a client replaced while its loop is still running. Held so they are not collected before they
# run: before 3.12 a bare create_task() is only weakly referenced.
_closing: set[asyncio.Task[None]] = set()
# Clients whose aclose() is queued on another thread's loop and has not started. A loop that stops first never runs
# the callback, so nothing would close them: _reap_unstarted_closes() drops their transports once that loop is gone.
_unstarted_closes: dict[int, tuple[httpx.AsyncClient, asyncio.AbstractEventLoop]] = {}
_unstarted_closes_lock = threading.Lock()


def _client() -> httpx.AsyncClient:
    """The engine's one xAI client. Its pool keeps connections open for GROK_KEEPALIVE_S, so a request reuses one
    instead of paying for a DNS lookup and a TLS handshake. Rebuilt if the event loop or the transport changes (tests).
    The client that was just replaced is closed, or its transport dropped if that loop is already gone, so the pool
    is not left to GC. The key is not on the client: each request sends it (``_auth``), so the pool never outlives
    a key change."""
    global _http, _http_loop, _http_transport
    # The loop and transport themselves, not their id(): a collected loop's id can be given to the next one, and a
    # client pooled on a closed loop would pass for this loop's. Holding them also keeps the ids from being reused.
    loop = asyncio.get_running_loop()
    _reap_unstarted_closes()
    if _http is None or _http.is_closed or _http_loop is not loop or _http_transport is not transport:
        old, old_loop = _http, _http_loop
        _http = httpx.AsyncClient(
            base_url=API_BASE,
            timeout=httpx.Timeout(TIMEOUT_S, connect=10),
            transport=transport,
            follow_redirects=False,  # the key must not follow a redirect to another host
            limits=httpx.Limits(
                max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY, keepalive_expiry=KEEPALIVE_S
            ),
        )
        _http_loop, _http_transport = loop, transport
        _release_replaced_client(old, old_loop)
    return _http


def _release_replaced_client(old: httpx.AsyncClient | None, old_loop: asyncio.AbstractEventLoop | None) -> None:
    """Close a live client ``_client`` is about to forget. Sync: schedule ``aclose()`` on that client's loop when
    the loop can still run it, otherwise drop the transport. An already-closed client has nothing left to release."""
    if old is None or old.is_closed:
        return
    if not _schedule_aclose(old, old_loop):
        _drop_transport(old)


def _schedule_aclose(client: httpx.AsyncClient, loop: asyncio.AbstractEventLoop | None) -> bool:
    """Schedule ``client.aclose()`` on ``loop``. False when that loop is gone or no longer running.

    From another thread the close is only queued, and True says no more than that: the loop may stop before it
    runs the callback. The client stays in ``_unstarted_closes`` until the callback starts, so
    ``_reap_unstarted_closes`` can release it if it never does."""
    if loop is None or loop.is_closed() or not loop.is_running():
        return False

    def _start() -> None:
        with _unstarted_closes_lock:
            _unstarted_closes.pop(id(client), None)
        if client.is_closed:  # reaped while this callback waited on a loop that had stopped
            return
        try:
            task = loop.create_task(client.aclose())
        except RuntimeError:
            _drop_transport(client)
            return
        _closing.add(task)
        task.add_done_callback(_forget_close_task)

    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    try:
        if running is loop:
            _start()
        else:
            with _unstarted_closes_lock:
                _unstarted_closes[id(client)] = (client, loop)
            loop.call_soon_threadsafe(_start)
    except RuntimeError:
        with _unstarted_closes_lock:
            _unstarted_closes.pop(id(client), None)
        return False
    return True


def _reap_unstarted_closes() -> None:
    """Drop the transport of every client whose queued ``aclose()`` can no longer start: its loop stopped or closed
    with the callback still waiting. Called whenever the pooled client is fetched or closed."""
    with _unstarted_closes_lock:
        gone = [key for key, (_, loop) in _unstarted_closes.items() if loop.is_closed() or not loop.is_running()]
        stranded = [_unstarted_closes.pop(key)[0] for key in gone]
    for client in stranded:
        if not client.is_closed:
            _drop_transport(client)


def _forget_close_task(task: asyncio.Task[None]) -> None:
    _closing.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so a failed aclose is not "never retrieved"


def _drop_transport(client: httpx.AsyncClient) -> None:
    """Release a client's pooled sockets without an event loop, and mark it closed.

    A loop that has already stopped cannot run ``aclose()``, and the client's ``__del__`` only warns, so the
    keep-alive sockets would stay open until process exit. The pool is cleared here and each stream closed.
    """
    transport = getattr(client, "_transport", None)
    pool = getattr(transport, "_pool", None)
    connections = list(getattr(pool, "_connections", None) or [])
    if pool is not None:
        # httpx's pool is private. Clearing it is best-effort: a stand-in transport may not have these
        # attributes, and the sockets copied above are still closed one by one.
        with suppress(Exception):
            pool._connections = []
            pool._closed = True
    for connection in connections:
        _close_connection_now(connection)
    state = getattr(client, "_state", None)
    closed = getattr(type(state), "CLOSED", None)
    if closed is not None:
        # Mark the client closed so ``__del__`` does not warn. A client that rejects the assignment is left as-is.
        with suppress(Exception):
            client._state = closed


def _close_connection_now(connection: Any) -> None:
    for obj in (connection, getattr(connection, "_connection", None)):
        if obj is None:
            continue
        stream = getattr(obj, "_network_stream", None)
        if stream is None:
            continue
        inner = getattr(stream, "_stream", None)
        for candidate in (stream, inner):
            close = getattr(candidate, "close", None)
            if close is None or asyncio.iscoroutinefunction(close):
                continue
            with suppress(Exception):  # the socket may already be closed; keep releasing the rest
                close()
        extra = getattr(inner, "extra", None)
        if not callable(extra):
            continue
        raw = None
        with suppress(Exception):  # anyio raises when this stream has no raw socket
            raw = extra(anyio.abc.SocketAttribute.raw_socket)
        if raw is None:
            continue
        closer = getattr(raw, "close", None)
        if closer is None:
            continue
        with suppress(Exception):  # the fd may already be closed
            closer()


async def _close_client() -> None:
    """Release the pooled client. Safe when its loop is already closed: test suites that build a loop per test call
    this from the fixture so the pool is not left to GC."""
    global _http, _http_loop, _http_transport
    client, loop = _http, _http_loop
    _http = _http_loop = _http_transport = None
    _reap_unstarted_closes()
    if client is None or client.is_closed:
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    # Same loop (the lifespan, or a fixture running on the client's loop): wait for the pool to close.
    if loop is None or loop is running:
        await client.aclose()
        return
    if not _schedule_aclose(client, loop):
        _drop_transport(client)


def _upstream_message(body: bytes) -> str:
    text = body.decode("utf-8", "replace").strip()
    return text[:300] if text else "(no body)"


def _upstream_error(r: httpx.Response, body: bytes, *, what: str) -> ApiError:
    """Map an xAI error status to the caller's answer."""
    detail = _upstream_message(body)
    status = r.status_code
    logger.warning("grok_upstream_error", what=what, status=status, detail=detail)
    if status in (401, 403) and what != "clone":
        return ApiError(502, "upstream authentication failed")
    if status == 404:
        return ApiError(404 if what == "delete" else 422, "xAI does not know that voice")
    if status == 400:
        return ApiError(422, "xAI refused the request")
    if status == 429:
        retry = r.headers.get("retry-after", "")
        return ApiError(503, "xAI rate limit reached", retry_after=int(retry) if retry.isdigit() else 5)
    if status >= 500:
        return ApiError(503, f"xAI is unavailable ({status})", retry_after=5)
    return ApiError(502, f"xAI answered {status}")


def _transport_error(exc: httpx.HTTPError) -> ApiError:
    if isinstance(exc, httpx.TimeoutException):
        return ApiError(504, "xAI did not answer in time")
    logger.warning("grok_upstream_unreachable", error=type(exc).__name__)
    return ApiError(502, f"xAI could not be reached ({type(exc).__name__})")


# ── Concurrency ───────────────────────────────────────────────────────────────

_slots = asyncio.Semaphore(CONCURRENCY)
_active = 0
_last_used = 0.0


@asynccontextmanager
async def _slot() -> AsyncIterator[None]:
    global _active, _last_used
    try:
        await asyncio.wait_for(_slots.acquire(), timeout=QUEUE_TIMEOUT_S)
    except TimeoutError:
        raise ApiError(503, "busy: every xAI slot is taken", retry_after=5) from None
    _active += 1
    try:
        yield
    finally:
        _active -= 1
        _last_used = time.time()
        _slots.release()


# ── Synthesis ─────────────────────────────────────────────────────────────────


def _voice(req: SynthesiseRequest) -> str:
    # Not stripped: ``"abc\n".strip()`` is ``"abc"``, which would pass the check and be sent to xAI.
    voice = req.voice_clone_id or req.speaker or DEFAULT_VOICE
    if not _VOICE_ID_RE.fullmatch(voice):
        raise ApiError(422, "voice_clone_id / speaker must match ^[A-Za-z0-9_-]{1,64}$")
    return voice


def _stream_latency(latency: int | None) -> int:
    """xAI's ``optimize_streaming_latency`` for a request: clamped to xAI's range [:data:`STREAM_LATENCY_MIN`,
    :data:`STREAM_LATENCY_MAX`], not refused, as ``speed`` is, and :data:`STREAM_LATENCY` when unset."""
    if latency is None:
        return STREAM_LATENCY
    return min(STREAM_LATENCY_MAX, max(STREAM_LATENCY_MIN, latency))


def _tts_body(req: SynthesiseRequest, *, stream: bool) -> dict[str, Any]:
    if len(req.text) > MAX_CHARS:
        raise ApiError(413, f"text is {len(req.text)} characters; this engine accepts at most {MAX_CHARS}")
    try:
        language = normalise_language(req.language)
    except LanguageError as exc:
        raise ApiError(422, str(exc)) from None
    body: dict[str, Any] = {
        "text": req.text,
        "voice_id": _voice(req),
        "language": language,
        "output_format": {"codec": "pcm", "sample_rate": SAMPLE_RATE},
        "text_normalization": TEXT_NORMALIZATION if req.text_normalization is None else req.text_normalization,
    }
    if req.speed is not None and math.isfinite(req.speed) and req.speed > 0:
        # Clamped, not refused, as on every engine: xAI's range is the contract's. Unset (or non-positive, or not a
        # number) is xAI's own default, 1.0.
        body["speed"] = min(SPEED_MAX, max(SPEED_MIN, req.speed))
    if req.replace:
        body["replace"] = req.replace
    if stream:
        body["optimize_streaming_latency"] = _stream_latency(req.optimize_streaming_latency)
    return body


def s16le_to_f32le(data: bytes) -> bytes:
    """Little-endian int16 PCM -> little-endian float32 in [-1, 1)."""
    return (np.frombuffer(data, dtype="<i2").astype("<f4") / 32768.0).tobytes()


def _error(exc: ApiError) -> JSONResponse:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
    return JSONResponse(status_code=exc.status, content={"error": exc.message}, headers=headers)


# ── Daily budget ──────────────────────────────────────────────────────────────

# Every character is billed and a consumer's token can leak or loop, so the engine bounds what a day can cost itself:
# GROK_MAX_CHARS limits one request, this limits their sum. The total is the engine's, not a per-consumer allowance:
# one caller can spend all of it, and every process that shares GROK_DATA_DIR shares that total. The file is the
# count: each charge and refund reads it, checks and writes it back under an exclusive lock on daily-chars/.lock, so
# neither two requests nor two processes can both take the last of it. That waits for the lock and the disk, so the
# routes run it in a thread (_budget_step), one at a time per process. The count is written under DATA_DIR, keyed by
# the UTC date, so a restart cannot spend the day's budget again.
# daily-chars/<YYYY-MM-DD>.json is not a media name, so /media and prune (*.wav) ignore it.
_budget_gate = asyncio.Lock()


def _utc_date(day: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(day * 86400))


def _budget_path(day: int) -> Path:
    return DATA_DIR / "daily-chars" / f"{_utc_date(day)}.json"


def _load_spent(day: int) -> int:
    """Characters already sent on this UTC day, from the data directory.

    No file means a new day (zero): deleting it, or an empty GROK_DATA_DIR, starts the day again. A record that
    cannot be read is treated as already spent, so a corrupt file cannot reset the cap to zero.
    """
    path = _budget_path(day)
    try:
        with path.open("rb") as handle:
            raw = handle.read(257)
    except FileNotFoundError:
        return 0
    except OSError:
        logger.warning("grok_daily_budget_unreadable")
        return DAILY_CHARS
    if len(raw) > 256:
        logger.warning("grok_daily_budget_unreadable")
        return DAILY_CHARS
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, ValueError):
        logger.warning("grok_daily_budget_unreadable")
        return DAILY_CHARS
    date = _utc_date(day)
    chars = data.get("chars") if isinstance(data, dict) and data.get("day") == date else None
    if isinstance(chars, bool) or not isinstance(chars, int) or chars < 0:
        logger.warning("grok_daily_budget_unreadable")
        return DAILY_CHARS
    return chars


def _write_spent(day: int, chars: int) -> None:
    """Record *chars* for this UTC day. A crash mid-write leaves the previous record, never a zeroed one.

    Raises OSError if the data directory cannot be written.
    """
    path = _budget_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"day": _utc_date(day), "chars": chars}))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
        # The rename is durable only once its directory is. A new daily-chars/ also has to be durable in DATA_DIR.
        for directory in (path.parent, DATA_DIR):
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    except BaseException:
        with suppress(FileNotFoundError):
            tmp.unlink()
        raise


def _spent_today() -> int:
    """The day's count as the data directory has it now: another process sharing GROK_DATA_DIR may have added to it
    since this one last looked, so no copy is kept in memory."""
    return _load_spent(int(time.time() // 86400))


@contextmanager
def _budget_locked():
    """Hold the budget's lock: exclusive among every process that shares GROK_DATA_DIR, until the block ends.

    Reading the count, checking it and writing it back is one step only under this, so the block never runs
    without it. Raises OSError when the lock cannot be taken (its file cannot be made or opened, or flock fails):
    the count's own file may still be writable then, and two processes that both ran unlocked would each pass the
    check on the same count."""
    directory = DATA_DIR / "daily-chars"
    directory.mkdir(parents=True, exist_ok=True)
    # O_NOFOLLOW: a symlink left at .lock would have every process lock whatever file it points at.
    fd = os.open(directory / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def _budget_unrecorded(reason: str, chars: int, exc: OSError) -> None:
    logger.warning("grok_daily_budget_persist_failed", reason=reason, chars=chars, error=type(exc).__name__)


def _charge(chars: int) -> int:
    """Count *chars* against GROK_DAILY_CHARS, or refuse with a 429 that says when the day ends. Returns the day
    (since the epoch, UTC) it was charged to, for _refund.

    The new total is stored before this returns, so a crash cannot drop a charge that was allowed through.
    A charge that cannot take the budget's lock, or cannot be stored, is refused with a 503.
    """
    try:
        with _budget_locked():
            day = int(time.time() // 86400)
            spent = _load_spent(day)
            if DAILY_CHARS and spent + chars > DAILY_CHARS:
                logger.warning("grok_daily_budget_spent", limit=DAILY_CHARS, spent=spent, asked=chars)
                raise ApiError(
                    429,
                    f"this engine's daily budget of {DAILY_CHARS} characters (GROK_DAILY_CHARS) is spent "
                    f"({spent} used, {chars} asked); it resets at midnight UTC",
                    retry_after=int(86400 - time.time() % 86400) + 1,
                )
            _write_spent(day, spent + chars)
            return day
    except OSError as exc:
        _budget_unrecorded("grok_daily_budget_unrecorded", chars, exc)
        raise ApiError(
            503, "the daily character budget could not be recorded under GROK_DATA_DIR; synthesis is refused"
        ) from None


def _refund(chars: int, day: int) -> None:
    """Give back a charge xAI never rendered (it refused the request, could not be reached, or sent no audio)."""
    try:
        with _budget_locked():
            if day != int(time.time() // 86400):
                return  # the day it was charged to is over
            _write_spent(day, max(0, _load_spent(day) - chars))
    except OSError as exc:
        # Keep the charge. Losing a refund over-counts; a missing record would let a restart spend again, and a
        # write made without the lock could undo another process's charge. A failed write leaves the previous
        # record, so a restart still holds the cap.
        _budget_unrecorded("grok_daily_budget_unrefunded", chars, exc)


async def _budget_step(step, *args):
    """Run _charge or _refund in a thread: either can wait on another process's lock and on the disk, and on the event
    loop that would stall every request, stream and /health. One runs at a time, so a held lock ties up one thread,
    not the pool. Shielded: a cancelled request (a disconnect) waits for its step, so a charge that was stored is
    known to the caller that has to give it back."""
    with anyio.CancelScope(shield=True):
        async with _budget_gate:
            return await asyncio.to_thread(step, *args)


async def _open_tts(client: httpx.AsyncClient, body: dict) -> httpx.Response:
    """Send POST /tts and return the open streaming response, or raise ApiError before any audio. The text is
    charged to the day's budget first, and given back if this raises. This returns before the body is read, so
    extensions["grok_charge"] is the (chars, day) taken: a caller gives it back when xAI's body ends or fails with no
    audio in it. A caller whose own client left keeps the charge: xAI took the text and may bill it, and a client
    that could undo its charge by leaving could spend past the day's budget."""
    chars = len(body["text"])
    day = await _budget_step(_charge, chars)
    try:
        response = await _send_tts(client, body)
    except BaseException:
        await _budget_step(_refund, chars, day)
        raise
    response.extensions["grok_charge"] = (chars, day)
    return response


async def _send_tts(client: httpx.AsyncClient, body: dict) -> httpx.Response:
    try:
        r = await client.send(client.build_request("POST", "/tts", json=body, headers=_auth()), stream=True)
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from None
    if r.status_code != 200:
        try:
            content = await r.aread()
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from None
        finally:
            await r.aclose()
        raise _upstream_error(r, content, what="tts")
    return r


class _RelayResponse(StreamingResponse):
    """A StreamingResponse that runs ``on_close`` however the response ends.

    A body generator's ``finally`` never runs if the generator is never started (the client goes before the headers
    are sent), so what the stream holds (a slot, an open xAI response) is released here, around the whole response.
    ``on_close`` runs shielded: a cancelled request (a disconnect, a shutdown) would otherwise stop it at its first
    await, and leave the slot or the response held.
    """

    def __init__(self, content, *, on_close, **kwargs):
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._on_close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await _close_client()


# Synthesis and the clone routes already take ARGUS_ECHO_CLONE_TOKENS; they keep that check.
_CALLER_EXEMPT = frozenset(
    {
        "/synthesise",
        "/synthesise/stream",
        "/clone-voice",
        "/clones/{voice_id}",
    }
)

# ── Caller bearer: optional on loopback, required off it ─────────────────────
# Non-admin writes that do not already take ARGUS_ADMIN_TOKEN or ARGUS_ECHO_CLONE_TOKENS take
# `Authorization: Bearer <ARGUS_ECHO_API_TOKEN>` (argus-cortex's check_bearer). GET, HEAD and OPTIONS pass, so /health
# and GET /clones stay reachable. With the token unset the gated routes stay open on a loopback bind (local use
# and compose's default ECHO_BIND) and answer 503 when the published bind is not loopback. A set token is
# required on loopback too. Read per request. The same block is in every argus-echo engine
# (tests/test_repo_rules.py checks they match).
_CALLER_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_caller_token_open_logged = False


def _caller_token() -> str:
    return (API_TOKEN.get() or "").strip()


def _caller_bind_is_loopback() -> bool:
    # Compose publishes on ECHO_BIND and passes that address as ARGUS_PUBLISHED_BIND. The image listens on
    # 0.0.0.0, so the published bind is what says whether anyone off this host can reach the port. A hand-run
    # server with no published bind uses UVICORN_HOST (unset counts as every interface).
    published = (suite_settings.get("ARGUS_PUBLISHED_BIND") or "").strip()
    if published:
        return is_loopback_host(published)
    listen = os.environ.get("UVICORN_HOST", "0.0.0.0").strip() or "0.0.0.0"
    return is_loopback_host(listen)


def _caller_token_required() -> bool:
    return bool(_caller_token()) or not _caller_bind_is_loopback()


def _caller_consumer_tokens_configured() -> bool:
    clone_tokens = globals().get("_clone_tokens")
    bearer_consumer = globals().get("_bearer_consumer")
    return bool(clone_tokens()) if callable(clone_tokens) and callable(bearer_consumer) else False


def _caller_matches_consumer(header: str | None) -> bool:
    bearer_consumer = globals().get("_bearer_consumer")
    return bool(bearer_consumer(header)) if callable(bearer_consumer) else False


async def _require_caller(conn: HTTPConnection) -> None:
    """Hold a write that is not already authenticated to ARGUS_ECHO_API_TOKEN (or a consumer's ARGUS_ECHO_CLONE_TOKENS bearer
    on engines that define one) when it is required."""
    global _caller_token_open_logged
    if conn.scope.get("type") == "http" and conn.scope.get("method") in _CALLER_READ_METHODS:
        return
    path = getattr(conn.scope.get("route"), "path", None)
    if path in _CALLER_EXEMPT:
        return
    if not _caller_token_required():
        if not _caller_token_open_logged:
            _caller_token_open_logged = True
            logger.info("caller_token_unset", routes="open because the bind is loopback")
        return
    token = _caller_token()
    if not token and not _caller_consumer_tokens_configured():
        raise StarletteHTTPException(
            status_code=503,
            detail=f"{API_TOKEN.name} is not configured, so this route is closed off a loopback bind",
        )
    header = conn.headers.get("authorization")
    ok_api = bool(token) and check_bearer(header, token)
    ok_consumer = _caller_matches_consumer(header)
    if not (ok_api or ok_consumer):
        raise StarletteHTTPException(
            status_code=401, detail="bearer token required", headers={"WWW-Authenticate": "Bearer"}
        )


# ── end of the caller bearer ─────────────────────────────────────────────────

app = FastAPI(
    title="argus-echo — Grok Voice TTS (xAI)",
    version="1.0.0",
    lifespan=lifespan,
    dependencies=[Depends(_require_caller)],
)

# FastAPI reads a route's body (JSON into memory, a multipart upload spooled to disk) before it runs the route's
# dependencies, so the consumer-token check comes after the whole body is in. Bound each POST route's body here,
# before the app sees it: by Content-Length when given, else counted as it streams.
_FORM_SLACK = 1024 * 1024
_BODY_CAPS = {
    "/clone-voice": lambda: MAX_CLIP_BYTES + _FORM_SLACK,
    "/synthesise": lambda: 8 * MAX_CHARS + _FORM_SLACK,
    "/synthesise/stream": lambda: 8 * MAX_CHARS + _FORM_SLACK,
}


class _BodyOverCap(Exception):
    pass


class _BodyCap:
    """Pure ASGI: 413 for a POST body over its route's cap (``_BODY_CAPS``), 400 for a malformed Content-Length."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        cap_for = _BODY_CAPS.get(scope.get("path", "")) if scope["type"] == "http" else None
        if cap_for is None or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        cap = cap_for()
        lengths = [value for name, value in scope["headers"] if name == b"content-length"]
        if len(lengths) > 1:
            return await self._bad_length(scope, receive, send, "Duplicate Content-Length")
        raw = lengths[0] if lengths else None
        if raw is not None:
            raw = raw.strip()
            if not raw.isdigit():
                return await self._bad_length(scope, receive, send, "Content-Length is not a number")
            if int(raw) > cap:
                return await self._refuse(scope, receive, send, cap)
        seen, over = 0, False

        async def counted():
            nonlocal seen, over
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > cap:
                    over = True
                    raise _BodyOverCap()
            return message

        async def guarded(message):
            if not over:
                await send(message)

        with suppress(_BodyOverCap):
            await self.app(scope, counted, guarded)
        if over:
            await self._refuse(scope, receive, send, cap)

    @staticmethod
    async def _bad_length(scope, receive, send, error: str):
        # Closed like the 413: the body is unread and its length unknown, so what follows on the socket can't be
        # told from the next request.
        await JSONResponse({"error": error}, 400, headers={"Connection": "close"})(scope, receive, send)

    @staticmethod
    async def _refuse(scope, receive, send, cap: int) -> None:
        logger.warning("request_body_too_large", path=scope.get("path"), cap_bytes=cap)
        body = {"error": f"request body is larger than {cap} bytes"}
        await JSONResponse(body, 413, headers={"Connection": "close"})(scope, receive, send)


app.add_middleware(_BodyCap)


@app.exception_handler(ApiError)
async def _api_error_handler(_request, exc: ApiError):
    return _error(exc)


# ── Clone routes: named consumer tokens ──────────────────────────────────────
# The routes that create, export, replace or delete a stored voice need `Authorization: Bearer <token>`, where the
# token is one of ARGUS_ECHO_CLONE_TOKENS: comma- or space-separated `consumer:token` pairs (environment or suite file),
# such as `argus-mask:<hex>,agent-composer:<hex>`. The matching consumer's name is logged on every call (never the
# token) and recorded as the clone's `owner` on create and import. A consumer may hold two tokens while it rotates.
# With no token configured the routes are closed (503) unless ARGUS_ECHO_CLONE_INSECURE=1 (1, true or yes) opens them for
# local development on a loopback bind only (see _clone_insecure); a configured token wins over it. A wrong or missing token is 401. Read per request, so
# rotating a token needs no restart. The same block is in every argus-echo TTS engine (tests/test_repo_rules.py
# checks they match); it belongs in argus-cortex's auth module, which has only an anonymous bearer today.
_CONSUMER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_CLONE_TOKEN_MIN_LEN = 16
_clone_tokens_warned: set[str] = set()


def _clone_insecure() -> bool:
    # Value check, not presence: blank or anything but 1/true/yes stays closed. Like the suite's ARGUS_ADMIN_INSECURE
    # it counts only on loopback: the server listens there (UVICORN_HOST; unset is every interface, as in the image)
    # and ARGUS_PUBLISHED_BIND is set and loopback, so it never opens the routes in a container or on a network.
    if (CLONE_INSECURE.get() or "").lower() not in ("1", "true", "yes"):
        return False
    listen = os.environ.get("UVICORN_HOST", "0.0.0.0").strip()
    published = os.environ.get("ARGUS_PUBLISHED_BIND", "").strip()
    return bool(listen and published) and is_loopback_host(listen) and is_loopback_host(published)


def _clone_tokens() -> list[tuple[str, str]]:
    """The usable ``(consumer, token)`` pairs of ARGUS_ECHO_CLONE_TOKENS. An entry that isn't ``name:token`` with a
    lower-case name and a token of at least 16 characters is skipped, as is a token already given to a consumer
    listed earlier; each is warned about once, by its position, never its content."""
    pairs: list[tuple[str, str]] = []
    taken: set[str] = set()
    entries = [e for e in re.split(r"[\s,]+", CLONE_TOKENS.get() or "") if e]
    for number, entry in enumerate(entries, start=1):
        name, sep, token = entry.partition(":")
        problem = None
        if not sep or not _CONSUMER_NAME_RE.fullmatch(name) or len(token) < _CLONE_TOKEN_MIN_LEN:
            problem = "not consumer:token, with a lower-case name and a token of 16+ characters"
        elif token in taken:
            problem = "its token is already another entry's"
        if problem:
            if f"{number}:{problem}" not in _clone_tokens_warned:
                _clone_tokens_warned.add(f"{number}:{problem}")
                logger.warning("clone_token_entry_skipped", variable=CLONE_TOKENS.name, entry=number, reason=problem)
            continue
        taken.add(token)
        pairs.append((name, token))
    return pairs


async def _clone_consumer(conn: HTTPConnection) -> str | None:
    """The consumer calling a clone route, or None when ARGUS_ECHO_CLONE_INSECURE opened it. Refuses everyone else."""
    route = f"{conn.scope.get('method', '')} {conn.url.path}"
    tokens = _clone_tokens()
    if not tokens:
        if _clone_insecure():
            logger.warning("clone_route_call", consumer=None, route=route, insecure=True)
            return None
        raise StarletteHTTPException(
            status_code=503, detail=f"{CLONE_TOKENS.name} is not configured, so this route is closed"
        )
    header = conn.headers.get("authorization")
    consumer = None
    for name, token in tokens:  # every token is compared, so the time taken doesn't say which one matched
        if check_bearer(header, token) and consumer is None:
            consumer = name
    if consumer is None:
        logger.warning("clone_route_refused", route=route)
        raise StarletteHTTPException(
            status_code=401, detail="a consumer's bearer token is required", headers={"WWW-Authenticate": "Bearer"}
        )
    logger.info("clone_route_call", consumer=consumer, route=route)
    return consumer


# ── end of the clone routes' guard ───────────────────────────────────────────

# ── Clone consent: optional record id, required when ARGUS_ECHO_REQUIRE_CONSENT is set
# Mask records a real person's release (argus_cortex.consent). /clone-voice accepts that
# record's id as the form field `consent_id` and stores it with the clone. Echo does not
# look the record up. Default off, so existing clients keep working. ARGUS_ECHO_REQUIRE_CONSENT=1
# (1, true or yes) refuses a clone that names none.

_CONSENT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_CONSENT_REQUIRED_ERROR = "clone-voice needs a consent_id while ARGUS_ECHO_REQUIRE_CONSENT is set"
_CONSENT_ID_ERROR = "consent_id must match ^[A-Za-z0-9._:-]{1,128}$"


def _require_consent() -> bool:
    return (REQUIRE_CONSENT.get() or "").lower() in ("1", "true", "yes")


def _consent_from_form(raw: str) -> tuple[str | None, str | None]:
    """``(consent_id, error)``. ``error`` is set when the form is refused."""
    value = (raw or "").strip()
    if not value:
        if _require_consent():
            return None, _CONSENT_REQUIRED_ERROR
        return None, None
    if not _CONSENT_ID_RE.fullmatch(value):
        return None, _CONSENT_ID_ERROR
    return value, None


# ── end of the clone consent


# ── Synthesis: the same named consumer tokens ────────────────────────────────
# Every utterance is billed to XAI_API_KEY's team, so on this engine /synthesise and /synthesise/stream take the
# clone routes' named consumer tokens (the block above): a consumer's ARGUS_ECHO_CLONE_TOKENS bearer, 401 without one,
# closed (503) while none is configured. Their development opt-out is their own, ARGUS_ECHO_GROK_SYNTHESIS_INSECURE=1 (loopback
# only, as for ARGUS_ECHO_CLONE_INSECURE): ARGUS_ECHO_CLONE_INSECURE is named for cloning and must not also open paid synthesis.
# The GPU engines' synthesis routes stay open (docs/api.md).


def _synthesis_insecure() -> bool:
    # The same value and loopback checks as _clone_insecure, on synthesis's own variable.
    if (SYNTHESIS_INSECURE.get() or "").lower() not in ("1", "true", "yes"):
        return False
    listen = os.environ.get("UVICORN_HOST", "0.0.0.0").strip()
    published = os.environ.get("ARGUS_PUBLISHED_BIND", "").strip()
    return bool(listen and published) and is_loopback_host(listen) and is_loopback_host(published)


async def _synthesis_consumer(conn: HTTPConnection) -> str | None:
    """The consumer calling a synthesis route, or None when ARGUS_ECHO_GROK_SYNTHESIS_INSECURE opened it. ARGUS_ECHO_CLONE_INSECURE
    never opens these routes."""
    if not _clone_tokens():
        route = f"{conn.scope.get('method', '')} {conn.url.path}"
        if _synthesis_insecure():
            logger.warning("synthesis_route_call", consumer=None, route=route, insecure=True)
            return None
        raise StarletteHTTPException(
            status_code=503, detail=f"{CLONE_TOKENS.name} is not configured, so this route is closed"
        )
    return await _clone_consumer(conn)  # a token is configured: the clone routes' check, which ignores the opt-outs


@app.post("/synthesise/stream", dependencies=[Depends(_synthesis_consumer)])
async def synthesise_stream(req: SynthesiseRequest):
    body = _tts_body(req, stream=True)
    slot = _slot()
    await slot.__aenter__()
    try:
        upstream = await _open_tts(_client(), body)
        charged = upstream.extensions["grok_charge"]
    except BaseException:
        await slot.__aexit__(None, None, None)
        raise

    released = False

    async def release() -> None:
        nonlocal released
        if released:
            return
        released = True
        await slot.__aexit__(None, None, None)  # no await inside: a cancelled scope can't interrupt it
        with anyio.CancelScope(shield=True):
            await upstream.aclose()  # back to the pool

    async def relay() -> AsyncIterator[bytes]:
        carry = b""  # an odd byte split across chunks waits for its other half
        n_bytes = 0
        ended = False  # xAI ended the body or it broke, as opposed to our client leaving
        try:
            async for chunk in upstream.aiter_bytes():
                data = carry + chunk
                cut = len(data) - len(data) % 2
                carry = data[cut:]
                if cut:
                    n_bytes += cut
                    yield s16le_to_f32le(data[:cut])
            ended = True
        except httpx.HTTPError as exc:
            ended = True
            # The 200 is sent, so the status can't change. Raising aborts the response: the connection closes without
            # the chunked body's terminator, and the client sees an incomplete response, not a clean end of truncated
            # audio (as on Miso and XTTS). Only the error's type: its text can carry the request.
            logger.warning("grok_stream_cut", error=type(exc).__name__, bytes=n_bytes)
            raise StreamAborted(f"xAI's stream failed: {type(exc).__name__}") from None
        finally:
            # A 200 that ended or broke with no samples is /synthesise's 502: xAI rendered nothing.
            if ended and n_bytes == 0:
                await _budget_step(_refund, *charged)
            logger.info("grok_streamed", voice=body["voice_id"], seconds=round(n_bytes / 2 / SAMPLE_RATE, 2))

    headers = {
        "X-Sample-Rate": str(SAMPLE_RATE),
        "X-Audio-Format": "pcm_f32le",
        "X-Channels": "1",
        "X-Echo-Watermark": "unknown",  # xAI documents a mark by default; this relay doesn't check for it
        "X-Echo-Engine": "grok",
        "X-Echo-Model": quote(body["voice_id"]),
        "X-Echo-Clone": quote(req.voice_clone_id or ""),
        "X-Echo-Renderer": "xai",
    }
    return _RelayResponse(relay(), on_close=release, media_type="application/octet-stream", headers=headers)


@app.post("/synthesise", dependencies=[Depends(_synthesis_consumer)])
async def synthesise(req: SynthesiseRequest):
    body = _tts_body(req, stream=False)
    pcm = bytearray()
    async with _slot():
        upstream = await _open_tts(_client(), body)
        charged = upstream.extensions["grok_charge"]
        try:
            async for chunk in upstream.aiter_bytes():
                pcm += chunk
                if len(pcm) > MAX_PCM_BYTES:
                    raise ApiError(502, f"xAI returned more than {MAX_PCM_BYTES // (SAMPLE_RATE * 2)} s of audio")
        except httpx.HTTPError as exc:
            if len(pcm) < 2:  # not one sample: as for a 200 with no audio, below
                await _budget_step(_refund, *charged)
            raise _transport_error(exc) from None
        finally:
            await upstream.aclose()
    if len(pcm) % 2:
        pcm = pcm[:-1]
    if not pcm:
        # 200 with no samples: xAI rendered nothing, so the characters charged before the call are given back.
        await _budget_step(_refund, *charged)
        raise ApiError(502, "xAI returned no audio")
    name = f"{uuid.uuid4().hex}.wav"
    await asyncio.to_thread(_store_wav, name, bytes(pcm))
    duration = len(pcm) / 2 / SAMPLE_RATE
    logger.info("grok_synthesised", voice=body["voice_id"], duration=round(duration, 2))
    return {
        "audio_url": f"{PUBLIC_URL}/media/{name}",
        "duration": duration,
        "duration_seconds": round(duration, 3),
        "format": "wav",
        # xAI offers no seed parameter, so never echo req.seed as if the audio were reproducible.
        "seed": None,
        "engine": "grok",
        "model": body["voice_id"],
        "clone": req.voice_clone_id or None,
        "renderer": "xai",
    }


# ── Stored audio ──────────────────────────────────────────────────────────────


def _store_wav(name: str, pcm: bytes) -> None:
    name = safe_name(name, pattern=_MEDIA_NAME_RE, label="media name")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = safe_join(DATA_DIR, f".{name}.part", label="media name")
    dest = safe_join(DATA_DIR, name, label="media name")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    tmp.replace(dest)
    _prune_media()


def _prune_media() -> None:
    """Drop WAVs older than GROK_MEDIA_TTL_S, then the oldest beyond GROK_MEDIA_MAX_FILES."""
    files = []
    for path in DATA_DIR.glob("*.wav"):
        try:
            files.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    files.sort()
    now = time.time()
    keep = []
    for mtime, path in files:
        if MEDIA_TTL_S > 0 and now - mtime > MEDIA_TTL_S:
            path.unlink(missing_ok=True)
        else:
            keep.append(path)
    if MEDIA_MAX_FILES > 0:
        for path in keep[: max(0, len(keep) - MEDIA_MAX_FILES)]:
            path.unlink(missing_ok=True)


@app.get("/media/{name}")
async def media(name: str):
    try:
        if not _MEDIA_NAME_RE.fullmatch(name):
            raise PathRefused("media name: is not a safe name")
        path = safe_join(DATA_DIR, safe_name(name, pattern=_MEDIA_NAME_RE), label="media name")
        root = Path(DATA_DIR).resolve()
        resolved = path.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise PathRefused("media name: is outside its root")
    except PathRefused:
        return JSONResponse(status_code=404, content={"error": "not found"})
    if not resolved.is_file():
        return JSONResponse(status_code=404, content={"error": "not found"})
    return FileResponse(resolved, media_type="audio/wav")


# ── Voices ────────────────────────────────────────────────────────────────────

_voices_cache: tuple[float | None, list[dict]] = (None, [])  # fetched=None: never fetched
_voices_lock = asyncio.Lock()


async def _get_json(path: str, *, what: str, params: dict | None = None) -> Any:
    try:
        r = await _client().get(path, params=params, headers=_auth())
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from None
    if r.status_code != 200:
        raise _upstream_error(r, r.content, what=what)
    try:
        return r.json()
    except ValueError:
        raise ApiError(502, f"xAI's {path} answer is not JSON") from None


@app.get("/speakers")
async def list_speakers():
    global _voices_cache
    async with _voices_lock:
        fetched, voices = _voices_cache
        if fetched is None or time.monotonic() - fetched > VOICES_TTL_S:
            data = await _get_json("/tts/voices", what="voices")
            items = data.get("voices") if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise ApiError(502, "xAI's /tts/voices answer has no `voices` list")
            voices = [v for v in items if isinstance(v, dict) and v.get("voice_id")]
            _voices_cache = (time.monotonic(), voices)
    languages = sorted(v for v in LANGUAGES.values() if v != "auto")
    return {
        "speakers": [
            {
                "id": v["voice_id"],
                "name": v["voice_id"],  # what a request's `speaker` takes, as on the other engines
                "display_name": v.get("name") or v["voice_id"],
                "language": "en",
                "languages": languages,
                "default": v["voice_id"] == DEFAULT_VOICE,
            }
            for v in voices
        ]
    }


def _clone_item(v: dict) -> dict:
    vid = str(v.get("voice_id"))
    return {
        "companion_id": vid,
        "voice_clone_id": vid,
        "name": v.get("name") or vid,
        "description": v.get("description"),
        "language": v.get("language"),
        "created_at": v.get("created_at"),
        "engine": "grok",
        "consent_id": None,
    }


@app.get("/clones")
async def list_clones():
    clones: list[dict] = []
    token: str | None = None
    consents = _read_consents()
    for _ in range(CLONE_PAGES):
        params: dict[str, Any] = {"limit": 100}
        if token:
            params["pagination_token"] = token
        data = await _get_json("/custom-voices", what="clones", params=params)
        items = data.get("voices") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ApiError(502, "xAI's /custom-voices answer has no `voices` list")
        clones += [
            {**_clone_item(v), "consent_id": consents.get(str(v.get("voice_id")))}
            for v in items
            if isinstance(v, dict) and v.get("voice_id")
        ]
        token = data.get("pagination_token")
        if not token:
            break
    if token:
        raise ApiError(502, "xAI's /custom-voices list is incomplete: more pages remain")
    return {"clones": clones}


CLONE_FORBIDDEN = (
    "xAI allows creating custom voices through the API on Enterprise plans only. Create the voice in the xAI console "
    "(console.x.ai), then use its voice id as voice_clone_id; it is listed in GET /clones."
)


# ── Owners: a voice made through /clone-voice is its creator's ────────────────
# xAI keeps the voice but knows nothing of echo's consumers, so the engine records the consumer that created each
# voice in GROK_DATA_DIR/owners.json. DELETE /clones/{voice_id} answers 404 to every other consumer, as Miso, XTTS
# and Qwen do (#141). A voice with no recorded owner (made in the console, before owners were recorded, under
# ARGUS_ECHO_CLONE_INSECURE, or left behind when its owner could not be written) is nobody's: no consumer's token deletes
# it, since a lost or never-written record must not hand the team's voices to every consumer. Only the anonymous
# ARGUS_ECHO_CLONE_INSECURE caller (development, loopback) deletes one. Reads and writes run under _owners_lock.

_owners_lock = asyncio.Lock()


def _owners_path() -> Path:
    return DATA_DIR / "owners.json"


def _read_owners() -> dict[str, str]:
    try:
        data = json.loads(_owners_path().read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        # Unreadable is not "no owners": failing open would let any consumer delete any voice.
        logger.error("grok_owners_unreadable", error=type(exc).__name__)
        raise ApiError(500, "the voice owner records are unreadable") from None
    # A malformed entry is unreadable too: dropping it would leave that voice unowned.
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        logger.error("grok_owners_unreadable", error="malformed")
        raise ApiError(500, "the voice owner records are unreadable")
    return {str(k): v for k, v in data.items()}


def _write_owners(owners: dict[str, str]) -> None:
    """Replace owners.json. A crash mid-write leaves the previous record; two writers never share one temp file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".owners.", suffix=".part", dir=DATA_DIR)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(owners, sort_keys=True))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(_owners_path())
        dir_fd = os.open(DATA_DIR, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            tmp.unlink()
        raise


# ── Consent: Grok keeps no meta.json, so the record lives against xAI's voice id ─
# A clone sends the source clip to xAI, which keeps the voice. The consent a caller names
# must cover that third-party send. Stored in GROK_DATA_DIR/consent.json, keyed by voice_id.


def _consents_path() -> Path:
    return DATA_DIR / "consent.json"


def _read_consents() -> dict[str, str]:
    try:
        data = json.loads(_consents_path().read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        logger.error("grok_consents_unreadable", error=type(exc).__name__)
        raise ApiError(500, "the voice consent records are unreadable") from None
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        logger.error("grok_consents_unreadable", error="malformed")
        raise ApiError(500, "the voice consent records are unreadable")
    return {str(k): v for k, v in data.items()}


def _write_consents(consents: dict[str, str]) -> None:
    """Replace consent.json. Same atomic write as owners.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".consent.", suffix=".part", dir=DATA_DIR)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(consents, sort_keys=True))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(_consents_path())
        dir_fd = os.open(DATA_DIR, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            tmp.unlink()
        raise


async def _record_voice(voice_id: str, consumer: str | None, consent_id: str | None) -> None:
    """Record a voice this request just made at xAI: its owner and its consent, under one hold of _owners_lock, so no
    other request sees the one without the other. If either can't be stored the voice is deleted at xAI and what was
    recorded for it is taken back. That delete is a network call, so it runs with the lock released."""
    failure: Exception | None = None
    unrecorded = "owner"
    async with _owners_lock:
        try:
            owners = _read_owners() if consumer is not None else {}
            existing = owners.get(voice_id)
            conflict = existing is not None and existing != consumer
            if not conflict:
                if consumer is not None and existing is None:
                    _write_owners({**owners, voice_id: consumer})
                if consent_id is not None:
                    unrecorded = "consent record"
                    _write_consents({**_read_consents(), voice_id: consent_id})
        except Exception as exc:  # ApiError, OSError, or unexpected read/write failure after the upload
            failure, conflict = exc, False
    if conflict:
        # Not deleted at xAI: the id is recorded as the other consumer's, so it may be their voice, and they can
        # delete it.
        logger.warning("grok_voice_owner_conflict", voice_id=voice_id, consumer=consumer)
        raise ApiError(409, f"voice {voice_id!r} is already owned by another consumer")
    if failure is None:
        return
    logger.error("grok_voice_record_failed", voice_id=voice_id, unrecorded=unrecorded, error=type(failure).__name__)
    removed = await _discard_voice(voice_id)
    if removed:
        await _forget_voice(voice_id, consumer)
    raise ApiError(
        500,
        f"the voice's {unrecorded} could not be stored under GROK_DATA_DIR, so the voice was "
        + ("deleted" if removed else f"left at xAI with no {unrecorded}: delete {voice_id!r} in the xAI console"),
    ) from None


async def _forget_voice(voice_id: str, consumer: str | None) -> None:
    """Best effort: drop the records of a voice that is gone from xAI. A record left behind grants nothing, and its
    owner's DELETE clears it."""
    try:
        async with _owners_lock:
            _drop_records(voice_id, consumer)
    except Exception as exc:
        logger.warning("grok_voice_records_left", voice_id=voice_id, error=type(exc).__name__)


def _drop_records(voice_id: str, consumer: str | None) -> None:
    """Remove a deleted voice's consent, then its owner. The owner goes last because it is what lets a retry of a
    delete that failed here finish it. The caller holds _owners_lock."""
    consents = _read_consents()
    if consents.pop(voice_id, None) is not None:
        _write_consents(consents)
    if consumer is None:
        return  # no consumer: nothing was recorded as owned
    owners = _read_owners()
    if owners.get(voice_id) == consumer:
        del owners[voice_id]
        _write_owners(owners)


@app.post("/clone-voice", dependencies=[Depends(_clone_consumer)])
async def clone_voice(
    consumer: str | None = Depends(_clone_consumer),
    audio: list[UploadFile] = File(...),
    companion_id: str = Form(...),
    voice_name: str = Form(""),
    reference_text: str = Form(""),  # accepted for parity; xAI needs no transcript
    language: str = Form(""),
    description: str = Form(""),
    consent_id: str = Form(""),
):
    consent_id, consent_error = _consent_from_form(consent_id)
    if consent_error:
        raise ApiError(422, consent_error)
    if len(audio) != 1:
        raise ApiError(422, "Grok Voice clones from exactly one clip (at most 120 s; 90-120 s recommended)")
    if not _VOICE_ID_RE.fullmatch(companion_id):
        raise ApiError(422, "companion_id must match ^[A-Za-z0-9_-]{1,64}$")
    try:
        data = await read_upload(audio[0], MAX_CLIP_BYTES, what="reference clip")
    except TooLarge as exc:
        raise ApiError(413, str(exc)) from None
    if not data:
        raise ApiError(422, "the reference clip is empty")
    form = {"name": (voice_name.strip() or companion_id)[:200]}
    if language.strip():
        try:
            form["language"] = normalise_language(language)
        except LanguageError as exc:
            raise ApiError(422, str(exc)) from None
    if description.strip():
        form["description"] = description.strip()[:1000]
    if consumer is not None:
        _read_owners()  # unreadable records refuse the clone here, before xAI makes a voice nobody could be given
    if consent_id is not None:
        _read_consents()  # unreadable records refuse the clone here, before the clip is sent to xAI
    filename = audio[0].filename or "reference.wav"
    content_type = audio[0].content_type or "application/octet-stream"
    try:
        r = await _client().post(
            "/custom-voices", data=form, files={"file": (filename, data, content_type)}, headers=_auth()
        )
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from None
    if r.status_code == 403:
        logger.info("grok_clone_forbidden", detail=_upstream_message(r.content))
        raise ApiError(403, CLONE_FORBIDDEN)
    if r.status_code not in (200, 201):
        raise _upstream_error(r, r.content, what="clone")
    try:
        voice = r.json()
    except ValueError:
        raise ApiError(502, "xAI's /custom-voices answer is not JSON") from None
    if not isinstance(voice, dict) or not voice.get("voice_id"):
        raise ApiError(502, "xAI's /custom-voices answer has no voice_id")
    item = _clone_item(voice)
    if consumer is not None or consent_id is not None:
        await _record_voice(item["companion_id"], consumer, consent_id)
    if consent_id is not None:
        item = {**item, "consent_id": consent_id}
    logger.info("grok_voice_cloned", voice_id=item["companion_id"], owner=consumer)
    return JSONResponse(status_code=201, content={**item, "status": "cloned", "requested_companion_id": companion_id})


def _custom_voice_path(voice_id: str) -> str:
    """xAI path for one custom voice.

    Quoted so a slash, ``?`` or newline cannot retarget the request. ``quote`` leaves ``.``
    unencoded, and httpx removes ``.`` and ``..`` as dot-segments, so an id that is empty or
    otherwise not one safe segment is rejected before the path is built.
    """
    if not _VOICE_ID_RE.fullmatch(voice_id):
        raise ApiError(422, "voice id must match ^[A-Za-z0-9_-]{1,64}$")
    return "/custom-voices/" + quote(voice_id, safe="")


async def _discard_voice(voice_id: str) -> bool:
    """Best effort: delete a voice this request just made at xAI and couldn't record an owner for. An unowned voice
    counts against the team's limit and no consumer's token can delete it. Whether it is gone."""
    try:
        r = await _client().delete(_custom_voice_path(voice_id), headers=_auth())
        removed = 200 <= r.status_code < 300 or r.status_code == 404
    except (httpx.HTTPError, ApiError) as exc:
        logger.warning("grok_voice_discard_failed", voice_id=voice_id, error=type(exc).__name__)
        return False
    if not removed:
        logger.warning("grok_voice_discard_failed", voice_id=voice_id, status=r.status_code)
    return removed


@app.delete("/clones/{voice_id}", dependencies=[Depends(_clone_consumer)])
async def delete_clone(voice_id: str, consumer: str | None = Depends(_clone_consumer)):
    if not _VOICE_ID_RE.fullmatch(voice_id):
        raise ApiError(422, "voice id must match ^[A-Za-z0-9_-]{1,64}$")
    async with _owners_lock:
        owner = _read_owners().get(voice_id)
    # A named consumer deletes only a voice recorded as its own. No record is not "anyone's": owners.json may
    # be lost, or the voice made in the console, by another engine on the same key, or by a /clone-voice whose
    # owner write and clean-up both failed. The delete at xAI cannot be undone.
    if owner != consumer:
        logger.warning(
            "grok_voice_delete_refused", voice_id=voice_id, consumer=consumer, recorded_owner=owner is not None
        )
        raise ApiError(404, f"voice {voice_id!r} not found")
    # Not under the lock: every clone and delete waits on it, and this can take as long as xAI does. An id's owner
    # never changes while the voice exists (a clone that would change it is a 409), so the check above still holds.
    try:
        # nosemgrep: request-url-outbound -- the client's base_url fixes the host; the id is one checked segment
        r = await _client().delete(_custom_voice_path(voice_id), headers=_auth())
    except httpx.HTTPError as exc:
        raise _transport_error(exc) from None
    async with _owners_lock:
        # A 404 for a voice that still had a record here (its owner's, or for ARGUS_ECHO_CLONE_INSECURE's caller its
        # consent) is a delete already done whose record write failed: take it as deleted so the stale record can be
        # cleared, not orphaned for good.
        already_gone = r.status_code == 404 and (owner is not None or voice_id in _read_consents())
        if not (200 <= r.status_code < 300 or already_gone):  # a 204 No Content is a delete done, not an error
            raise _upstream_error(r, r.content, what="delete")
        _drop_records(voice_id, consumer)
    logger.info("grok_voice_deleted", voice_id=voice_id)
    return {"status": "deleted", "companion_id": voice_id, "objects": 1}


# ── Health ────────────────────────────────────────────────────────────────────


def _key_set() -> bool:
    return bool(os.environ.get("XAI_API_KEY", "").strip())


@functools.lru_cache(maxsize=1)
def _runtime() -> dict:
    import importlib.metadata
    import platform

    out: dict = {"python": platform.python_version()}
    for name in ("httpx", "numpy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _health_fields() -> dict:
    ready = _key_set()
    body = {
        "engine": "grok",
        "languages": sorted(v for v in LANGUAGES.values() if v != "auto"),
        "honoured_fields": list(HONOURED_FIELDS),
        "model": "xai/tts",
        "device": "remote",  # hosted by xAI; this process holds no model and no GPU memory
        "hosted": True,
        "api_base": API_BASE,
        "default_voice": DEFAULT_VOICE,
        "model_state": "cpu" if ready else "error",
        "daily_chars": {"limit": DAILY_CHARS or None, "used": _spent_today()},
        # Whether /synthesise and /synthesise/stream need a consumer's bearer token right now (they are 503 while
        # this is true and no token is configured).
        "synthesis_token_required": bool(_clone_tokens()) or not _synthesis_insecure(),
        "busy": _active > 0,
        "idle_s": round(time.time() - _last_used, 1) if _last_used and not _active else None,
        "image": {"version": ECHO_VERSION, "revision": ECHO_REVISION, "runtime": _runtime()},
    }
    if not ready:
        body["error"] = "XAI_API_KEY is not set"
    return body


async def _key_check() -> DependencyCheck:
    ok = _key_set()
    return DependencyCheck(ok=ok, detail=None if ok else "XAI_API_KEY is not set")


install_health(
    app,
    service="argus-echo",
    version=ECHO_VERSION,
    build=ECHO_REVISION,
    capabilities=CAPABILITIES,
    checks={"api_key": _key_check},
    extra=_health_fields,
    check_ttl_s=0,
)

if not _key_set():
    logger.warning("xai_api_key_unset", hint="set XAI_API_KEY; every synthesis request answers 503 until then")
