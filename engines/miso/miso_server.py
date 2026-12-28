"""
Miso TTS server — FastAPI, port 8034 (drop-in for the XTTS-v2 sidecar).

Wraps MisoLabs/MisoTTS (8B, Sesame-CSM-style, Mimi 24 kHz) behind the same
HTTP contract as an XTTS-v2 sidecar, so a client that already speaks it (a
chat app's voice proxy, a Wyoming bridge) only needs its TTS URL pointed here.

Endpoints (mirroring the XTTS sidecar):
  POST /synthesise          — JSON → audio uploaded to storage, returns {audio_url,...}
  POST /synthesise/stream   — JSON → raw 24 kHz mono float32 PCM (pcm_f32le)
  POST /analyze-clips       — multipart clips → per-clip quality score + ordering
  POST /clone-voice         — multipart clips → one-shot clone (ref audio+text), stored
  GET  /clones              — list stored clones (meta.json sidecars)
  GET  /clones/{id}/download — clone prompt.safetensors + meta.json as a zip
  DELETE /clones/{id}       — remove stored clone + evict in-memory cache
  POST /clones/import       — import a downloaded voice archive (zip)
  GET  /speakers            — built-in speaker ids (Miso is clone-first)
  GET  /health              — readiness + model/device/GPU state
  GET  /media/{key}         — serve generated audio (generated/*, local backend)
  POST /admin/{evict,unload,wake} — bearer ARGUS_ADMIN_TOKEN (closed when unset)

A Miso "voice clone" is one-shot: we store the (preprocessed) reference audio
at 24 kHz mono + its transcript + speaker id as prompt.safetensors, then pass it as a
conditioning Segment to generate() at synth time. This mirrors XTTS's
`voice_clones/{companion_id}/{prompt.safetensors,meta.json}` storage layout so /clones,
download and import keep working. Stored prompts and clone archives
(download/import) are both prompt.safetensors, so no pickle is ever loaded.

Native sample rate: 24 kHz (Mimi) — identical to XTTS, so no resample needed in
the Wyoming bridge or browser PCM path.

Env vars:
  MISO_MODEL            — HF repo id or local path (default MisoLabs/MisoTTS)
  MISO_DEVICE           — "cuda" (default) or "cpu"
  MISO_PORT             — listen port (default 8034)
  MISO_PRELOAD          — "1" to load at startup, "0" (default) lazy on first use
  MISO_MAX_AUDIO_MS     — per-utterance ceiling (default 30000)
  MISO_MIN_WORDS_PER_S  — slowest reading rate the length budget allows for
                          (default 1.6). Each utterance may run for
                          MISO_LENGTH_PAD_S + words / this, capped by
                          MISO_MAX_AUDIO_MS. Lower it if slow voices get cut off.
  MISO_LENGTH_PAD_S     — fixed seconds added to that budget (default 1.5)
  MISO_FADE_IN_MS       — fade-in at the start of an utterance (default 5, 0 = off)
  MISO_FADE_OUT_MS      — fade-out at the end of an utterance (default 30, 0 = off).
                          /synthesise/stream holds this much back from each chunk
                          until the next chunk or the end of the stream.
  MISO_CONTEXT_MAX_SEGMENTS — max request `context` segments (default 2)
  MISO_CONTEXT_MAX_SECONDS  — max total request context audio (default 20)
  MISO_TEMPERATURE      — default sampling temperature (default 0.9).
                          A request `temperature`, then a clone meta.json
                          `temperature`, override this. Clamped to 0.1–1.5.
  MISO_TOPK             — default top-k (default 50). Same override order
                          (`topk` on the request, then meta.json). A request
                          below 1 is rejected; other overrides are clamped to 1–200.
  MISO_DEFAULT_SPEAKER  — integer speaker id for non-clone synth (default 0)
  MISO_STREAM_CHUNK_MS  — PCM chunk granularity for /synthesise/stream (default 240)
  MISO_REF_MAX_SECONDS  — cap on stored reference audio (default 20)
  MISO_MAX_CLIP_MB      — largest reference clip /clone-voice and /analyze-clips
                          accept, per clip (default 50); larger is 413
  MISO_MAX_ARCHIVE_MB   — largest zip /clones/import accepts (default 64); larger is 413
  MISO_MAX_CLIPS        — most clips one /clone-voice or /analyze-clips takes (default
                          10). With MISO_MAX_CLIP_MB it caps the whole upload body,
                          which is refused before Starlette spools it to disk.
  ARGUS_ADMIN_TOKEN     — /admin/* needs `Authorization: Bearer <token>`; unset = closed (503)
                          unless the dev opt-out applies (ARGUS_ADMIN_INSECURE=1 on a loopback listener).
  MISO_STT_URL          — echo's speech-to-text engine (whisper, `POST /transcribe`).
                          When set, /clone-voice with an empty `reference_text`
                          transcribes each clip there; a failure is a 502/503/504,
                          never a silent empty transcript. An empty value means no
                          transcription: it does not fall through to the suite-wide
                          ARGUS_WHISPER_URL (that would upload reference clips without
                          an explicit opt-in). MISO_WHISPER_URL is the old name and
                          still counts. `off` keeps transcription off. A value that is
                          not an http(s) URL stops the server at startup.
  MISO_STT_TIMEOUT_S    — per-clip timeout for that call (default 60)
  Idle lifecycle (unloaded → cpu → gpu, like the XTTS and ModernBERT sidecars):
  MISO_KEEP_ALIVE_GPU   — idle s on GPU before leaving it (default 300).
                          -1 = stay on GPU for ever, 0 = leave right after each request.
  MISO_KEEP_ALIVE_CPU   — idle s parked on CPU before a full unload (default 0).
                          0 = skip the CPU stage: drop straight from GPU to
                          unloaded, freeing system RAM (the 8B model holds ~17 GB
                          of RSS on CPU). -1 = keep it on CPU for ever.
                          With MISO_DEVICE=cpu the model is always on CPU. If either
                          keep-alive is -1 it never unloads; otherwise the two values
                          add up to its idle time before unloading.
  MISO_OOM_RETRY_AFTER_S — Retry-After on a 503 for a CUDA OOM (default 30).
                          A failed load keeps no partial copy in RAM.

  GPU lock watchdog (one generation at a time):
  MISO_GEN_TIMEOUT_PAD_S, MISO_GEN_TIMEOUT_FACTOR — a generation is abandoned
                          after PAD + FACTOR × its audio budget in s (30, 6)
  MISO_LOCK_WAIT_S      — wait for the GPU before 503 busy (default 120, 0 = for ever)
  MISO_STREAM_STALL_S   — stop a stream whose client stops reading (default 30)
  MISO_STREAM_CHUNK_TIMEOUT_S — end a stream when no chunk comes for this long (60)
  MISO_STUCK_AFTER_S    — lock held this long → /health 503 "stuck"
                          (default: longest possible generation + stall + 60)
  MISO_STUCK_EXIT       — "1" (default) exits the process when stuck, so the
                          container's restart policy brings it back

  Storage (audio_url + clone persistence):
  MISO_STORAGE_BACKEND  — "local" (default) or "s3"
  MISO_DATA_DIR         — local backend root (default ./miso-data)
  MISO_PUBLIC_URL       — public base for local audio_url (default http://<host>:<port>)
  S3_ENDPOINT_URL / S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY /
  S3_BUCKET_NAME / S3_PUBLIC_URL  — used when MISO_STORAGE_BACKEND=s3
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import ctypes
import functools
import gc
import io
import ipaddress
import itertools
import json
import math
import os
import random
import re
import socket
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from urllib.parse import quote, urlsplit
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Optional


import structlog

# argus-cortex 0.19's logger factory is a get_logger that takes one positional
# argument. A newer structlog calls that factory (and get_logger itself) as
# get_logger(a, b, c, cache_logger_on_first_use=...), which is the TypeError every
# HTTP test hit. Accept the extra arguments and forward a name. Installed before
# argus-cortex imports so a `from structlog import get_logger` binds this wrapper.
_structlog_get_logger = structlog.get_logger


def _call_with_name(fn, args, kwargs):
    # Choose the calling convention from fn's signature, then call it once: a TypeError raised inside fn is a real
    # error and propagates (never swapped for a fallback logger). Extra positionals from newer structlog are
    # dropped; keywords the signature accepts are kept, and only the rest are dropped.
    import inspect

    call_args = (args[0],) if args and isinstance(args[0], str) else ()
    try:
        signature = inspect.signature(fn)
    except ValueError:  # no signature to read (some builtins): pass the keywords as given
        return fn(*call_args, **kwargs)
    try:
        signature.bind(*call_args, **kwargs)
    except TypeError:
        params = signature.parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = dict(kwargs)
        else:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in params
                and params[key].kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
        try:
            signature.bind(*call_args, **kwargs)
        except TypeError:
            kwargs = {}
    return fn(*call_args, **kwargs)


def _tolerant_get_logger(*args, **kwargs):
    if len(args) <= 1:
        try:
            return _structlog_get_logger(*args, **kwargs)
        except TypeError:
            return _call_with_name(_structlog_get_logger, args, kwargs)
    return _call_with_name(_structlog_get_logger, args, kwargs)


def _tolerate_factory(factory):
    if factory is None or getattr(factory, "_echo_factory_wrapped", False):
        return factory

    def wrapped(*args, **kwargs):
        # Bind first so a TypeError raised inside factory is a real error and is not retried. Extra structlog
        # arguments that the signature rejects go through _call_with_name, which calls factory once.
        import inspect

        try:
            signature = inspect.signature(factory)
        except ValueError:  # no signature to read (some builtins)
            return factory(*args, **kwargs)
        try:
            signature.bind(*args, **kwargs)
        except TypeError:
            return _call_with_name(factory, args, kwargs)
        return factory(*args, **kwargs)

    wrapped._echo_factory_wrapped = True
    return wrapped


structlog.get_logger = _tolerant_get_logger
if hasattr(structlog, "stdlib") and callable(getattr(structlog.stdlib, "get_logger", None)):
    structlog.stdlib.get_logger = _tolerant_get_logger

_structlog_configure = structlog.configure


def _configure(*args, **kwargs):
    if "logger_factory" in kwargs:
        kwargs["logger_factory"] = _tolerate_factory(kwargs["logger_factory"])
    return _structlog_configure(*args, **kwargs)


structlog.configure = _configure

from argus_cortex.auth import admin_bearer, check_bearer
from argus_cortex.net import is_loopback_host, plaintext_credential_host
from argus_cortex.gpu import aregistered, coordinator_from_env
from argus_cortex.resident import admin_evict, admin_wake
from stt_opt_in import stt_opt_in, stt_url, suite_whisper_ignored
from argus_cortex.service import DependencyCheck, install_health
from argus_cortex import ModelState, clamp01
from argus_cortex import settings as suite_settings
from declared import API_TOKEN, CLONE_INSECURE, CLONE_TOKENS, REQUIRE_CONSENT
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import HTTPConnection
from argus_cortex.limits import BadInput, TooLarge, read_upload
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

# argus-cortex may have configured structlog during import via a saved reference
# to configure(). Wrap that factory too; the proxy below binds it on first use.
try:
    _live = getattr(structlog._config, "_CONFIG", None)
except Exception:
    _live = None
if isinstance(_live, dict) and _live.get("logger_factory") is not None:
    _live["logger_factory"] = _tolerate_factory(_live["logger_factory"])

logger = structlog.get_logger("miso_server")

# Values the suite's services share (HF_TOKEN, the S3 credentials, ARGUS_ADMIN_TOKEN) may live in argus-cortex's suite
# file (/etc/argus/suite.env in a container). Copy the ones this process was not given into the environment before
# anything below, or a library, reads it. What the environment already sets wins; no file, nothing happens.
suite_settings.apply()

# The image's identity, baked in at build time (release.yml); None for a local build. /health reports it as `image`.
ECHO_VERSION: Optional[str] = os.getenv("ECHO_VERSION", "").strip() or None
ECHO_REVISION: Optional[str] = os.getenv("ECHO_REVISION", "").strip() or None
SEED_MAX = 2**32 - 1  # numpy's legacy seed range, and every engine's contract bound

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_SOURCE = os.getenv("MISO_MODEL", "MisoLabs/MisoTTS")
DEVICE = os.getenv("MISO_DEVICE", "cuda")
PORT = int(os.getenv("MISO_PORT", "8034"))
PRELOAD = os.getenv("MISO_PRELOAD", "0") == "1"
MAX_AUDIO_MS = float(os.getenv("MISO_MAX_AUDIO_MS", "30000"))
TEMPERATURE = float(os.getenv("MISO_TEMPERATURE", "0.9"))
TOPK = int(os.getenv("MISO_TOPK", "50"))
# Per-request and per-clone overrides are clamped into these ranges so a typo
# cannot push sampling into a regime that clips, rambles, or collapses.
TEMPERATURE_MIN = 0.1
TEMPERATURE_MAX = 1.5
TOPK_MIN = 1
TOPK_MAX = 200
DEFAULT_SPEAKER = int(os.getenv("MISO_DEFAULT_SPEAKER", "0"))


def _num_speakers_from_env() -> int:
    """MISO_NUM_SPEAKERS is read once at import: a bad value stops startup rather than failing /speakers per request."""
    raw = os.getenv("MISO_NUM_SPEAKERS", "2")
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"MISO_NUM_SPEAKERS must be a non-negative integer, got {raw!r}")
    return n


NUM_SPEAKERS = _num_speakers_from_env()
STREAM_CHUNK_MS = int(os.getenv("MISO_STREAM_CHUNK_MS", "240"))
# Incremental decode granularity for /synthesise/stream. Each Miso frame is 80 ms
# of audio; we decode the first few frames quickly for low first-byte latency,
# then larger batches to amortise the per-decode overhead.
STREAM_FIRST_FRAMES = int(os.getenv("MISO_STREAM_FIRST_FRAMES", "5"))
STREAM_DECODE_FRAMES = int(os.getenv("MISO_STREAM_DECODE_FRAMES", "12"))
REF_MAX_SECONDS = float(os.getenv("MISO_REF_MAX_SECONDS", "20"))
# Upload caps. A clip is cut to REF_MAX_SECONDS after decoding, but callers send
# whole recordings to pick from: 50 MB is ~4 min of 48 kHz 16-bit stereo WAV and
# far longer in mp3/ogg. A clone archive holds prompt.safetensors (at most
# _MAX_PROMPT_BYTES, ~2 MB for 20 s of 24 kHz float32) and meta.json.
MAX_CLIP_BYTES = int(float(os.getenv("MISO_MAX_CLIP_MB", "50")) * 1024 * 1024)
MAX_ARCHIVE_BYTES = int(float(os.getenv("MISO_MAX_ARCHIVE_MB", "64")) * 1024 * 1024)
MAX_CLIPS = int(os.getenv("MISO_MAX_CLIPS", "10"))
# Starlette spools every multipart file to a temp file before a handler runs,
# so read_upload's caps bound memory, not disk (smk762/voluptas#30). _UploadBodyCap
# caps the whole body of each upload route first: its files plus form fields
# and multipart framing (_FORM_SLACK).
_FORM_SLACK = 1024 * 1024
_MAX_FORM_FIELDS = 16
_UPLOAD_BODY_CAPS = {
    "/analyze-clips": lambda: MAX_CLIPS * MAX_CLIP_BYTES + _FORM_SLACK,
    "/clone-voice": lambda: MAX_CLIPS * MAX_CLIP_BYTES + _FORM_SLACK,
    "/clones/import": lambda: MAX_ARCHIVE_BYTES + _FORM_SLACK,
}
# Length budget (#3): a generation may run for LENGTH_PAD_S plus the time a slow
# reader (MIN_WORDS_PER_S) needs for the text, never more than MAX_AUDIO_MS. This
# stops a short sentence that misses its end-of-speech frame running on for 30 s.
MIN_WORDS_PER_S = float(os.getenv("MISO_MIN_WORDS_PER_S", "1.6"))
LENGTH_PAD_S = float(os.getenv("MISO_LENGTH_PAD_S", "1.5"))
# Edge fades (#5), in ms. 0 disables a fade.
FADE_IN_MS = float(os.getenv("MISO_FADE_IN_MS", "5"))
FADE_OUT_MS = float(os.getenv("MISO_FADE_OUT_MS", "30"))
# Request context (#4): previous utterances a client sends back for continuity.
CONTEXT_MAX_SEGMENTS = int(os.getenv("MISO_CONTEXT_MAX_SEGMENTS", "2"))
CONTEXT_MAX_SECONDS = float(os.getenv("MISO_CONTEXT_MAX_SECONDS", "20"))
FRAME_MS = 80  # one Miso/Mimi frame
# Head-room on the prompt-length estimate (Mimi frame rounding, tokenizer drift).
CONTEXT_TOKEN_MARGIN = 8
# Fills an empty /clone-voice reference_text. Env only: a request can't point Miso at a URL.
# An empty MISO_STT_URL does not fall through to ARGUS_WHISPER_URL. MISO_WHISPER_URL (the old name) still
# counts as opt-in. `off` stops there. A value that is not an http(s) URL stops the server at startup
# (PeerRefused names the variable, never the value).
def _stt_url() -> str:
    return stt_url()


STT_URL = _stt_url()
# Which Miso variable opted in, or None when clips are not sent. /health and clone-voice logs name it.
STT_SOURCE = stt_opt_in() if STT_URL else None
# ARGUS_WHISPER_URL is set, but reference clips are not uploaded there.
STT_SUITE_WHISPER_IGNORED = suite_whisper_ignored() and not STT_URL
STT_TIMEOUT_S = float(os.getenv("MISO_STT_TIMEOUT_S", "60"))
# Tests swap in an httpx.MockTransport; None is a real network transport.
_STT_TRANSPORT = None
# Idle lifecycle: gpu → cpu → unloaded. -1 keeps the
# model in that stage for ever, 0 leaves it at once. CPU defaults to 0 because an
# 8B model parked on CPU holds ~17 GB of RSS, which starves a shared host.
KEEP_ALIVE_GPU = float(os.getenv("MISO_KEEP_ALIVE_GPU", "300"))
KEEP_ALIVE_CPU = float(os.getenv("MISO_KEEP_ALIVE_CPU", "0"))
# Retry-After (s) on a 503 for a GPU OOM while loading or generating.
OOM_RETRY_AFTER_S = int(os.getenv("MISO_OOM_RETRY_AFTER_S", "30"))
# GPU-lock watchdog (#9). Generation runs at about a quarter of real time, so a
# generation may take MISO_GEN_TIMEOUT_PAD_S + MISO_GEN_TIMEOUT_FACTOR × its
# audio budget before it is abandoned.
GEN_TIMEOUT_PAD_S = float(os.getenv("MISO_GEN_TIMEOUT_PAD_S", "30"))
GEN_TIMEOUT_FACTOR = float(os.getenv("MISO_GEN_TIMEOUT_FACTOR", "6"))
# How long a request waits for the GPU before answering 503 busy (0 = for ever).
LOCK_WAIT_S = float(os.getenv("MISO_LOCK_WAIT_S", "120"))
# A stream stops generating when its client takes no chunk for this long.
STREAM_STALL_S = float(os.getenv("MISO_STREAM_STALL_S", "30"))
# A stream gives up when the model produces no chunk for this long.
STREAM_CHUNK_TIMEOUT_S = float(os.getenv("MISO_STREAM_CHUNK_TIMEOUT_S", "60"))
STUCK_EXIT = os.getenv("MISO_STUCK_EXIT", "1") == "1"
STUCK_CHECK_S = 15.0


def _generation_deadline_s(max_audio_ms: float) -> float:
    """Wall-clock limit for one generation with this audio budget."""
    return GEN_TIMEOUT_PAD_S + GEN_TIMEOUT_FACTOR * max_audio_ms / 1000.0


# Past any legitimate hold: the longest generation, then a stalled hand-off.
STUCK_AFTER_S = float(os.getenv("MISO_STUCK_AFTER_S", "0")) or (
    _generation_deadline_s(MAX_AUDIO_MS) + STREAM_STALL_S + 60.0
)

SAMPLE_RATE = 24000  # Mimi codec output; confirmed from generator.sample_rate at load
ANALYZE_SCORE_THRESHOLD = float(os.getenv("MISO_ANALYZE_THRESHOLD", "60"))
REF_PREPROCESS = os.getenv("MISO_PREPROCESS", "1") == "1"

# Miso supports English only.
SUPPORTED_LANGS = ["en"]
# The optional /synthesise fields Miso applies, listed in /health as `honoured_fields`; it accepts and ignores the
# contract's others (voice_description, instruction, emotion, device).
HONOURED_FIELDS = ["voice_clone_id", "speaker", "language", "speed", "seed", "temperature", "topk", "context"]


def _primary_language(value: Optional[str]) -> str:
    """ISO code without its region (`en-US`, `en_GB` → `en`); empty → `en`."""
    code = (value or "").strip().lower().replace("_", "-").split("-", 1)[0]
    return code or "en"


def _language_refused(value: Optional[str]) -> Optional[JSONResponse]:
    """422 for a language Miso can't speak, instead of mispronouncing it; None when supported."""
    if _primary_language(value) in SUPPORTED_LANGS:
        return None
    return JSONResponse(
        status_code=422,
        content={
            "error": f"Miso supports English only (language 'en'); got {value!r}",
            "supported_languages": list(SUPPORTED_LANGS),
        },
    )

_CLONE_CACHE_MAX = 50


# ── Storage backends ──────────────────────────────────────────────────────────
# The XTTS contract uploads WAVs and clone artifacts to MinIO and returns public
# URLs. The default is a local filesystem backend that this service serves at
# GET /media/<key>, so no object store is needed. Switch to S3 (same layout)
# with MISO_STORAGE_BACKEND=s3.

STORAGE_BACKEND = os.getenv("MISO_STORAGE_BACKEND", "local").strip().lower()
DATA_DIR = os.path.abspath(os.getenv("MISO_DATA_DIR", os.path.join(os.getcwd(), "miso-data")))


def _bind_host() -> str:
    """The address the script listens on: this machine only unless UVICORN_HOST says otherwise."""
    return os.environ.get("UVICORN_HOST", "").strip() or "127.0.0.1"


def _detect_outbound_ip() -> str:
    """Non-loopback interface address chosen by the kernel for outbound traffic, or '' when offline."""
    for family, target in ((socket.AF_INET, ("192.0.2.1", 80)), (socket.AF_INET6, ("2001:db8::1", 80))):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect(target)
                addr = str(probe.getsockname()[0]).split("%", 1)[0]
                if addr and not is_loopback_host(addr):
                    return addr
        except OSError:
            continue
    return ""


def _default_public_url() -> str:
    explicit = os.getenv("MISO_PUBLIC_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    host = os.getenv("MISO_PUBLIC_HOST", "").strip()
    if host:
        if "/" in host or any(ch.isspace() for ch in host):
            raise ValueError(
                f"MISO_PUBLIC_HOST must be a host only, not a URL (got {host!r}); use MISO_PUBLIC_URL for a full URL"
            )
        candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        if ":" in candidate or host.startswith("[") or host.endswith("]"):
            try:
                ipaddress.ip_address(candidate)
            except ValueError as exc:
                raise ValueError(
                    f"MISO_PUBLIC_HOST takes a host only, not host:port (got {host!r}); "
                    "use MISO_PUBLIC_URL for a full URL"
                ) from exc
    bind = _bind_host().strip()
    if bind.startswith("[") and bind.endswith("]"):
        bind = bind[1:-1]
    if not host and bind not in ("", "0.0.0.0", "::"):
        # A specific bind is the address this server answers on; the hostname may be another interface.
        host = bind
    if not host:
        try:
            resolved = socket.gethostbyname(socket.gethostname())
        except Exception:
            resolved = ""
        if resolved and not is_loopback_host(resolved):
            host = resolved
        else:
            # Debian's 127.0.1.1 (and any other loopback) is unreachable for remote callers on a wildcard bind.
            host = _detect_outbound_ip() or "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"  # an IPv6 literal, wherever it came from: unbracketed, its colons run into the port's
    return f"http://{host}:{PORT}"


class Storage:
    """put/get/list/exists over an opaque object key (XTTS S3 key layout)."""

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        raise NotImplementedError

    def get(self, key: str) -> bytes:
        raise NotImplementedError

    def exists(self, key: str) -> bool:
        raise NotImplementedError

    def list_keys(self, prefix: str) -> list[str]:
        raise NotImplementedError

    def delete(self, key: str) -> bool:
        raise NotImplementedError

    def url_for(self, key: str) -> str:
        raise NotImplementedError


# put() writes to "<key>.tmp-<uuid4 hex>" and renames it; list_keys() hides only that exact shape,
# so a client key that merely contains ".tmp" is still listed.
_TMP_SUFFIX = re.compile(r"\.tmp-[0-9a-f]{32}$")


class LocalStorage(Storage):
    def __init__(self, root: str, public_url: str) -> None:
        # _path compares against os.path.commonpath, which normalises, so the root
        # must be normalised too ("./media/" would otherwise refuse every key).
        self.root = os.path.abspath(root)
        self.public_url = public_url.rstrip("/")
        os.makedirs(self.root, exist_ok=True)

    def _path(self, key: str) -> str:
        # GET /media/{key:path} passes a client-chosen key, so every key is
        # confined to the root here: no NUL or backslash, and no `..` that
        # climbs out once normalised. A leading "/" is taken as relative.
        if "\x00" in key or "\\" in key:
            raise ValueError("invalid key")
        safe = os.path.normpath(key).lstrip("/")
        if safe == ".." or safe.startswith("../"):
            raise ValueError("invalid key")
        path = os.path.join(self.root, safe)
        if os.path.commonpath([self.root, path]) != self.root:
            raise ValueError("invalid key")
        return path

    @staticmethod
    def _open_tmp(tmp: str):
        """Open the temp file, creating its directory. A concurrent delete()
        prunes empty parents, so it can remove the directory between makedirs
        and open; make it again rather than fail the write."""
        for attempt in range(3):
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            try:
                return open(tmp, "wb")
            except FileNotFoundError:
                if attempt == 2:
                    raise

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._path(key)
        tmp = f"{path}.tmp-{uuid.uuid4().hex}"
        try:
            with self._open_tmp(tmp) as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            # Don't leave the partial file: list_keys() hides it and nothing else removes it.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise
        # The URL names the key as it was stored (_path normalises "a//b" and "./a"), not as it was given.
        return self.url_for(os.path.relpath(path, self.root).replace(os.sep, "/"))

    def get(self, key: str) -> bytes:
        with open(self._path(key), "rb") as f:
            return f.read()

    def exists(self, key: str) -> bool:
        return os.path.isfile(self._path(key))

    def list_keys(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        # Keys are compared in the form _path() resolved, so "./voices/", "/voices/" and "voices//" list what
        # "voices/" does. A trailing "/" is kept: "voices/" must not match "voices-old/x".
        rel_base = os.path.relpath(base, self.root).replace(os.sep, "/")
        if rel_base == ".":
            prefix = ""
        else:
            prefix = rel_base + ("/" if prefix.endswith("/") else "")
        # Only "" and "dir/" name a directory to walk. Without the "/", "voices/a" also matches "voices/a.json"
        # beside the directory, so the walk starts at its parent whether or not the directory exists.
        root = base if rel_base == "." or prefix.endswith("/") else os.path.dirname(base)
        out: list[str] = []
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if _TMP_SUFFIX.search(name):
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, self.root).replace(os.sep, "/")
                if rel.startswith(prefix):
                    out.append(rel)
        return out

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if not os.path.isfile(path):
            return False
        os.remove(path)
        parent = os.path.dirname(path)
        while parent.startswith(self.root) and parent != self.root:
            try:
                os.rmdir(parent)
                parent = os.path.dirname(parent)
            except OSError:
                break
        return True

    def url_for(self, key: str) -> str:
        return f"{self.public_url}/media/{quote(key, safe='/')}"


class S3Storage(Storage):
    def __init__(self) -> None:
        self.endpoint = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
        # No default credentials: a deployment that forgot them must not start
        # on MinIO's well-known root account.
        self.access_key = os.getenv("S3_ACCESS_KEY_ID", "").strip()
        self.secret_key = os.getenv("S3_SECRET_ACCESS_KEY", "").strip()
        if not (self.access_key and self.secret_key):
            raise RuntimeError(
                "MISO_STORAGE_BACKEND=s3 needs S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY; there are no defaults"
            )
        # Refuse an endpoint or bucket boto3 can't use here, at startup, rather than on the first put_object after
        # a clip has been rendered (XTTS and Qwen do the same; INVARIANTS.md).
        endpoint = urlsplit(self.endpoint.strip())
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
            raise RuntimeError(f"S3_ENDPOINT_URL must be an http(s) URL, got {self.endpoint!r}")
        self.endpoint = self.endpoint.strip()
        self.bucket = os.getenv("S3_BUCKET_NAME", "voice").strip()
        if not self.bucket:
            raise RuntimeError("S3_BUCKET_NAME must be set")
        # Unset or empty (compose passes an empty one), the public base follows the endpoint and bucket the objects
        # went to, path-style, rather than a fixed localhost URL that resolves to nothing the engine stored.
        explicit = os.getenv("S3_PUBLIC_URL", "").strip().rstrip("/")
        self.public_url = explicit or f"{self.endpoint.rstrip('/')}/{self.bucket}"
        public = urlsplit(self.public_url)
        if public.scheme not in ("http", "https") or not public.netloc:
            raise RuntimeError(f"S3_PUBLIC_URL must be an http(s) URL, got {self.public_url!r}")
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
            )
        return self._client

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return self.url_for(key)

    def get(self, key: str) -> bytes:
        buf = io.BytesIO()
        self.client.download_fileobj(self.bucket, key, buf)
        return buf.getvalue()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            # Only "not there" is False. Access denied, a missing bucket, throttling or a 5xx is raised: answered as
            # "not found", delete() would report a clone gone that is still stored (XTTS and Qwen do the same).
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code == "NoSuchKey":
                return False
            if code in ("404", "NotFound"):
                # HEAD returns no body, so S3 reports a missing bucket with the same 404/NotFound code as a missing
                # key; confirm the bucket exists before answering False.
                self.client.head_bucket(Bucket=self.bucket)
                return False
            raise

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def delete(self, key: str) -> bool:
        if not self.exists(key):
            return False
        self.client.delete_object(Bucket=self.bucket, Key=key)
        return True

    def url_for(self, key: str) -> str:
        return f"{self.public_url}/{quote(key, safe='/')}"


def _make_storage() -> Storage:
    if STORAGE_BACKEND == "s3":
        logger.info("storage_backend", backend="s3")
        return S3Storage()
    store = LocalStorage(DATA_DIR, _default_public_url())
    logger.info("storage_backend", backend="local", root=DATA_DIR, public_url=store.public_url)
    return store


_storage = _make_storage()


# ── Model lifecycle ───────────────────────────────────────────────────────────


class MisoLoadError(RuntimeError):
    """The model could not be made ready. `oom` → a CUDA out-of-memory (retryable)."""

    def __init__(self, message: str, oom: bool = False) -> None:
        super().__init__(message)
        self.oom = oom


def _is_oom(exc: BaseException) -> bool:
    with contextlib.suppress(Exception):  # classification only: anything torch can't inspect is not an OOM
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    return "out of memory" in str(exc).lower()


def _rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 1024**2, 1)
    except Exception:
        return None


def _mem_fields() -> dict:
    """RSS and VRAM figures for lifecycle log lines."""
    fields: dict = {"rss_mb": _rss_mb()}
    gpu = _gpu_memory_info()
    if gpu:
        fields["vram_allocated_mb"] = gpu["allocated_mb"]
        fields["vram_reserved_mb"] = gpu["reserved_mb"]
    return fields


def _empty_cuda_cache() -> None:
    """Return every free cached CUDA segment to the driver.

    cuBLAS keeps a workspace (~8 MB) from the caching allocator for as long as
    the process lives. It is usually carved out of a large segment that the
    model load allocated, so it pins that whole segment: empty_cache() alone
    left ~2 GB reserved after unload (smk762/voluptas#26). Clearing the workspaces first
    lets empty_cache() release it; cuBLAS allocates a new one on its next call.
    Only call this when no GPU work is running."""
    with contextlib.suppress(Exception):  # best-effort cache release; there may be no CUDA context
        import torch

        if not torch.cuda.is_available():
            return
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear is not None:
            torch.cuda.synchronize()
            clear()
        torch.cuda.empty_cache()


def _release_host_memory() -> None:
    """Free dropped tensors and hand the heap back to the OS."""
    gc.collect()
    _empty_cuda_cache()
    with contextlib.suppress(Exception):  # glibc keeps freed arenas mapped, so RSS would not fall without malloc_trim; elsewhere it is absent
        _libc().malloc_trim(0)


@functools.lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    return ctypes.CDLL("libc.so.6")


class MisoModelManager:
    """Lazy three-state lifecycle (unloaded → cpu → gpu), mirroring the XTTS
    sidecar. Miso is a single graph, so device moves are plain .to().

    Idle: MISO_KEEP_ALIVE_GPU s after the last request the model leaves the GPU,
    either parked on CPU for MISO_KEEP_ALIVE_CPU s or (CPU = 0) unloaded at once.
    A request is "in flight" from hold() until it releases the GPU lock; the
    evict loop never demotes or unloads under one."""

    def __init__(self) -> None:
        self._state = ModelState.UNLOADED
        self._error: Optional[str] = None
        self._generator = None
        self._last_used = 0.0
        self._load_lock = asyncio.Lock()
        self._gen_lock = asyncio.Lock()  # serialise GPU generation (single GPU)
        self._evict_task: Optional[asyncio.Task] = None
        # Loads whose caller was cancelled: kept so the task isn't collected before it settles the state.
        self._detached_loads: set[asyncio.Task] = set()
        # Requests between ensure_ready() and run_locked(): the GPU lock does not
        # cover them yet, but the evict loop must not pull the model away.
        self._holds = 0
        # Who holds gen_lock, for logs and /health (#9).
        self._busy_since: Optional[float] = None
        self._busy_request: Optional[str] = None
        self._busy_endpoint: Optional[str] = None

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def generator(self):
        return self._generator

    @property
    def gen_lock(self) -> asyncio.Lock:
        return self._gen_lock

    @property
    def error(self) -> Optional[str]:
        return self._error

    @asynccontextmanager
    async def hold(self):
        """Mark a request in flight; the idle evict waits until it ends."""
        self._holds += 1
        try:
            yield
        finally:
            self._holds -= 1
            self.touch()

    def _in_use(self) -> bool:
        return self._holds > 0 or self._gen_lock.locked()

    def _ready_for_generation(self) -> bool:
        if self._generator is None:
            return False
        # Demoted after ensure_ready(): an 8B generation on CPU would crawl.
        return not (DEVICE.startswith("cuda") and self._state == ModelState.CPU)

    def busy_info(self) -> Optional[dict]:
        """The request holding the GPU lock and for how long, or None."""
        if self._busy_since is None:
            return None
        return {
            "request_id": self._busy_request,
            "endpoint": self._busy_endpoint,
            "busy_s": round(time.monotonic() - self._busy_since, 1),
        }

    async def acquire_gen(self, request_id: str, endpoint: str, **log_fields) -> bool:
        """Wait up to MISO_LOCK_WAIT_S for the GPU lock. False → caller answers 503.

        On True the caller must hand the lock to run_locked() without awaiting
        anything in between; run_locked() releases it when the work returns."""
        t0 = time.monotonic()
        task = asyncio.ensure_future(self._gen_lock.acquire())
        try:
            done, _ = await asyncio.wait({task}, timeout=LOCK_WAIT_S if LOCK_WAIT_S > 0 else None)
        except BaseException:  # request cancelled while waiting
            self._abandon_acquire(task)
            raise
        if not done:
            self._abandon_acquire(task)
            logger.warning(
                "miso_gen_lock_busy", request_id=request_id, endpoint=endpoint,
                waited_s=round(time.monotonic() - t0, 1), holder=self.busy_info(),
            )
            return False
        if not self._ready_for_generation():
            # /admin/unload or /admin/evict ran between ensure_ready() and here.
            # Don't run on a None generator, or an 8B generation on CPU.
            self._gen_lock.release()
            self.touch()
            logger.warning(
                "miso_not_ready_after_lock", request_id=request_id, endpoint=endpoint,
                model_state=self._state.value,
            )
            return False
        self._busy_since = time.monotonic()
        self._busy_request = request_id
        self._busy_endpoint = endpoint
        logger.info(
            "miso_gen_lock_acquired", request_id=request_id, endpoint=endpoint,
            wait_s=round(self._busy_since - t0, 2), **log_fields,
        )
        return True

    def _abandon_acquire(self, task: asyncio.Future) -> None:
        # If the acquire wins the race with cancel(), give the lock straight back.
        task.cancel()

        def _give_back(t: asyncio.Future) -> None:
            if not t.cancelled() and t.exception() is None:
                self._gen_lock.release()
                self.touch()  # the evict loop may have skipped while we held it

        task.add_done_callback(_give_back)

    def run_locked(self, fn, *args) -> asyncio.Future:
        """Run fn(*args) in a worker thread that owns the GPU lock.

        The lock is released when the thread returns, whatever becomes of the
        request, so a cancelled or abandoned client cannot leak it. A thread that
        never returns keeps it; /health and the stuck watchdog report that.

        The caller gets a shield over the work: cancelling it (wait_for, a
        disconnect) must not mark the work done, or the lock would be released
        while the thread is still generating on the GPU."""
        work = asyncio.get_running_loop().run_in_executor(None, fn, *args)

        def _done(f: asyncio.Future) -> None:
            if not f.cancelled():
                f.exception()  # mark retrieved; a request that timed out won't read it
            self._release_gen()

        work.add_done_callback(_done)
        fut = asyncio.shield(work)
        # The /stream caller never awaits its future: don't log its exception as unretrieved.
        fut.add_done_callback(lambda f: f.cancelled() or f.exception())
        return fut

    def _release_gen(self) -> None:
        held = round(time.monotonic() - self._busy_since, 2) if self._busy_since else None
        logger.info("miso_gen_lock_released", request_id=self._busy_request, endpoint=self._busy_endpoint, held_s=held)
        self._busy_since = self._busy_request = self._busy_endpoint = None
        self._gen_lock.release()
        self.touch()

    def _load(self) -> None:
        from generator import load_miso_8b

        logger.info("loading_miso", model=MODEL_SOURCE, device=DEVICE, **_mem_fields())
        gen = load_miso_8b(DEVICE, model_path_or_repo_id=MODEL_SOURCE)
        self._generator = gen
        global SAMPLE_RATE
        SAMPLE_RATE = int(getattr(gen, "sample_rate", SAMPLE_RATE))
        logger.info("miso_loaded", sample_rate=SAMPLE_RATE, **_mem_fields())

    def _move(self, device: str) -> None:
        import torch

        gen = self._generator
        if gen is None:
            return
        gen._model.to(device=torch.device(device))
        # Keep auxiliary modules (mimi codec, watermarker) on the same device.
        for attr in ("_audio_tokenizer", "_watermarker"):
            mod = getattr(gen, attr, None)
            if mod is not None and hasattr(mod, "to"):
                try:
                    mod.to(torch.device(device))
                except Exception:
                    logger.warning("aux_module_move_failed", module=attr, device=device, exc_info=True)
                    raise
        gen.device = torch.device(device)
        if device == "cpu":
            _empty_cuda_cache()

    async def ensure_ready(self) -> None:
        """Load or promote the model to MISO_DEVICE. Raises MisoLoadError.

        A failed load or promotion keeps nothing: no partial copy stays in RAM
        or VRAM, so a GPU OOM can simply be retried later.

        The work runs as its own task, shielded from the caller. A request cancelled
        mid-load (its client hung up) can't stop the worker thread, so the task goes
        on and settles the state: it is never left at LOADING, which every later
        request would answer with 503, or out of step with where a promotion put
        the weights."""
        task = asyncio.ensure_future(self._ensure_ready())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                self._detached_loads.add(task)
                task.add_done_callback(self._forget_detached_load)
            raise
        # Armed here, not in the task: the caller runs on from this line without yielding to the loop, so an
        # immediate evict (keep-alive 0) can't run before the caller has taken the model.
        self._arm_evict()

    def _forget_detached_load(self, task: asyncio.Task) -> None:
        self._detached_loads.discard(task)
        # Retrieved: _ensure_ready() has logged a failure and set the state.
        if not task.cancelled() and task.exception() is None:
            self._arm_evict()  # loaded for a caller that left: the idle lifecycle still applies

    async def _ensure_ready(self) -> None:
        async with self._load_lock:
            failure: Optional[tuple[str, bool, str]] = None
            if self._state in (ModelState.UNLOADED, ModelState.ERROR):
                self._state = ModelState.LOADING
                try:
                    await asyncio.to_thread(self._load)
                    self._state = ModelState.GPU if DEVICE.startswith("cuda") else ModelState.CPU
                    self._error = None
                except Exception as exc:
                    failure = (str(exc), _is_oom(exc), "miso_load_failed")
                    # The traceback's frames still reference whatever load_miso_8b
                    # had built; clear them so that copy can be freed.
                    traceback.clear_frames(exc.__traceback__)
            elif self._state == ModelState.CPU and DEVICE.startswith("cuda"):
                try:
                    await asyncio.to_thread(self._move, DEVICE)
                    self._state = ModelState.GPU
                    logger.info("miso_promoted_gpu", **_mem_fields())
                except Exception as exc:
                    # Weights may now be split across devices; start over instead.
                    failure = (str(exc), _is_oom(exc), "miso_promote_failed")
                    traceback.clear_frames(exc.__traceback__)
            if failure is not None:
                # Raised outside the except block so no __context__ keeps the
                # original exception (and its frames) alive.
                message, oom, event = failure
                self._generator = None
                # gc + malloc_trim over a ~17 GB heap: keep it off the event loop.
                await asyncio.to_thread(_release_host_memory)
                self._state = ModelState.UNLOADED if oom else ModelState.ERROR
                self._error = message
                logger.error(event, error=message, oom=oom, **_mem_fields())
                raise MisoLoadError(message, oom=oom)
            self._last_used = time.monotonic()

    async def demote_to_cpu(self, if_idle: bool = False) -> None:
        async with self._load_lock:
            if self._state != ModelState.GPU or not DEVICE.startswith("cuda"):
                return
            if if_idle and self._in_use():
                return  # a request arrived while the evict loop waited for the lock
            failure: Optional[str] = None
            # Never move weights while a generation (incl. a stream) is running.
            async with self._gen_lock:
                try:
                    await asyncio.to_thread(self._move, "cpu")
                except Exception as exc:
                    # Weights may now be split across devices, as after a failed
                    # promotion in ensure_ready(): drop the model, don't keep "gpu".
                    failure = str(exc)
                    traceback.clear_frames(exc.__traceback__)
                    self._generator = None
            if failure is not None:
                await asyncio.to_thread(_release_host_memory)
                self._state = ModelState.UNLOADED
                self._error = failure
                logger.error("miso_demote_failed", error=failure, **_mem_fields())
                return
            self._state = ModelState.CPU
            logger.info("miso_demoted_cpu", keep_alive_cpu=KEEP_ALIVE_CPU, **_mem_fields())

    async def unload(self, if_idle: bool = False) -> None:
        async with self._load_lock:
            if if_idle and self._in_use():
                return  # a request arrived while the evict loop waited for the lock
            # The evict loop itself calls unload(); don't cancel ourselves.
            if (
                self._evict_task
                and not self._evict_task.done()
                and self._evict_task is not asyncio.current_task()
            ):
                self._evict_task.cancel()
            if self._generator is None and self._state == ModelState.UNLOADED:
                return
            from_state = self._state.value
            before = _mem_fields()
            # Wait for any in-flight generation before dropping the model.
            async with self._gen_lock:
                self._generator = None
            await asyncio.to_thread(_release_host_memory)
            self._state = ModelState.UNLOADED
            after = _mem_fields()
            logger.info(
                "miso_unloaded", from_state=from_state,
                rss_mb_before=before.get("rss_mb"), **after,
            )

    def touch(self) -> None:
        self._last_used = time.monotonic()
        self._arm_evict()

    def _arm_evict(self) -> None:
        if self._evict_task and not self._evict_task.done():
            self._evict_task.cancel()
        self._evict_task = None
        if KEEP_ALIVE_GPU < 0 or self._state == ModelState.UNLOADED:
            return  # pinned to the GPU, or nothing to evict
        self._evict_task = asyncio.create_task(self._evict_loop())

    def _idle_s(self) -> float:
        return time.monotonic() - self._last_used

    async def _evict_loop(self) -> None:
        # Whoever is using the model re-arms this on release (hold() exit,
        # _release_gen), so a busy check just ends the loop. Re-arming here
        # would spin when a keep-alive is 0.
        try:
            await asyncio.sleep(max(KEEP_ALIVE_GPU, 0))
            if self._in_use() or self._idle_s() < KEEP_ALIVE_GPU:
                return
            # Shielded: a re-arm cancels this task, and a transition cut off
            # half-way would leave _state out of step with the weights.
            if KEEP_ALIVE_CPU == 0:
                await asyncio.shield(self.unload(if_idle=True))  # skip the CPU stage: free the RAM too
                return
            await asyncio.shield(self.demote_to_cpu(if_idle=True))
            if KEEP_ALIVE_CPU < 0:
                return  # parked on CPU for ever
            await asyncio.sleep(KEEP_ALIVE_CPU)
            if self._in_use() or self._idle_s() < KEEP_ALIVE_GPU + KEEP_ALIVE_CPU:
                return
            await asyncio.shield(self.unload(if_idle=True))
        except asyncio.CancelledError:
            pass
        except Exception:
            # Nothing awaits this task; log instead of dying with an unretrieved exception.
            logger.error("miso_evict_failed", state=self._state.value, exc_info=True)


_mgr = MisoModelManager()
_clone_cache: OrderedDict = OrderedDict()
_clone_cache_lock = threading.Lock()
# Held across a stored clone's owner check and writes (the prompt, meta.json, cache entry), so a create, import or
# delete of one id can't act on an owner another request has just changed. Striped by id: a fixed number of locks,
# and unrelated ids rarely wait.
_clone_write_locks = tuple(threading.Lock() for _ in range(64))


def _clone_write_lock(companion_id: str) -> threading.Lock:
    return _clone_write_locks[hash(companion_id) % len(_clone_write_locks)]


def _gpu_memory_info() -> dict | None:
    with contextlib.suppress(Exception):  # /health reports memory when it can; a failed probe omits it
        import torch

        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            return {
                "allocated_mb": round(torch.cuda.memory_allocated(dev) / 1024**2, 1),
                "reserved_mb": round(torch.cuda.memory_reserved(dev) / 1024**2, 1),
                "total_mb": round(torch.cuda.get_device_properties(dev).total_memory / 1024**2, 1),
            }
    return None


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", (name or "").strip().lower()).strip("-")
    return slug or f"voice-{int(time.time())}"


# Companion ids become storage path segments (`voice_clones/{id}/...`), so they
# are restricted to a strict allowlist: no '/', '\\', '.', '..' or empty ids
# that could escape the clone namespace or address every clone at once.
_COMPANION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CLONE_KEY_RE = re.compile(r"^voice_clones/([A-Za-z0-9_-]{1,64})/prompt\.pt$")


def _is_valid_companion_id(companion_id) -> bool:
    return isinstance(companion_id, str) and bool(_COMPANION_ID_RE.fullmatch(companion_id))


def _clone_prompt_key(companion_id: str) -> str:
    """Map a companion id or full `voice_clones/{id}/prompt.pt` key to its key.

    Anything else (traversal, other prefixes, unsafe characters) is rejected so
    callers can't steer storage reads onto arbitrary objects.
    """
    cid = (companion_id or "").strip()
    if "/" in cid:  # already a full key
        if not _CLONE_KEY_RE.fullmatch(cid):
            raise ValueError(f"Invalid voice clone id: {companion_id!r}")
        return cid
    if not _is_valid_companion_id(cid):
        raise ValueError(f"Invalid voice clone id: {companion_id!r}")
    return f"voice_clones/{cid}/prompt.pt"


def _prompt_object(clone_key: str) -> str:
    """Where a clone's prompt is stored, for its key (its voice_clone_id, ``voice_clones/<id>/prompt.pt``)."""
    return clone_key.removesuffix("prompt.pt") + "prompt.safetensors"


class CloneNotMigratedError(ValueError):
    """A stored clone is still the pickle an older version wrote, which this server does not read."""

    def __init__(self, clone_id: str):
        super().__init__(
            f"Voice clone {clone_id} is stored in the old pickled format, which is no longer read. "
            "Run migrate_clones.py (docs/voice-cloning.md#migrate-stored-clones)"
        )


def _clone_stored(clone_key: str) -> bool:
    """Whether a clone is stored, migrated or not."""
    return _storage.exists(_prompt_object(clone_key)) or _storage.exists(clone_key)


def _load_clone(clone_id: str):
    """Load a stored Miso clone {ref_audio, ref_text, speaker} by its key."""
    key = _clone_prompt_key(clone_id)
    with _clone_cache_lock:
        cached = _clone_cache.get(key)
        if cached is not None:
            _clone_cache.move_to_end(key)
            return cached

    try:
        raw = _storage.get(_prompt_object(key))
    except Exception as exc:
        # exists() is False only for an object that isn't there, and raises when storage can't say. So a clone is
        # "not found" only when it is missing: an outage or a refused read is a server error, which a client retries.
        if _storage.exists(_prompt_object(key)):
            raise
        if _storage.exists(key):
            logger.error("clone_not_migrated", clone_id=clone_id)
            raise CloneNotMigratedError(clone_id) from exc
        raise ValueError(f"Voice clone not found: {clone_id}") from exc
    try:
        prompt = _prompt_from_safetensors(raw)
    except Exception as exc:
        raise ValueError(f"Voice clone is malformed: {clone_id} ({exc})") from exc

    with _clone_cache_lock:
        _clone_cache[key] = prompt
        _clone_cache.move_to_end(key)
        while len(_clone_cache) > _CLONE_CACHE_MAX:
            _clone_cache.popitem(last=False)
    return prompt


def _clamp_temperature(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("temperature must be finite")
    return min(TEMPERATURE_MAX, max(TEMPERATURE_MIN, number))


def _clamp_topk(value: int) -> int:
    number = int(value)
    return min(TOPK_MAX, max(TOPK_MIN, number))


def _coerce_temperature(value) -> float | None:
    """Return a clamped temperature, or None when the value is absent or unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return _clamp_temperature(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: an integer too large for a float
        return None


def _coerce_topk(value) -> int | None:
    """Return a clamped top-k, or None when the value is absent or unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: an integer too large for a float
        return None
    if not math.isfinite(number):
        return None
    return _clamp_topk(int(round(number)))


# Env defaults, clamped once at import (fallbacks only for a NaN/inf env value).
_DEFAULT_TEMPERATURE = _coerce_temperature(TEMPERATURE) or 0.9
_DEFAULT_TOPK = _coerce_topk(TOPK) or 50


def _sampling_params(req, meta: dict | None) -> tuple[float, int]:
    """Resolve temperature and top-k.

    Request fields win, then the clone's meta.json, then MISO_TEMPERATURE /
    MISO_TOPK. Out-of-range numbers are clamped; junk in meta.json is ignored
    so a hand-edited sidecar cannot fail synthesis.
    """
    if not isinstance(meta, dict):
        meta = {}
    # Coerced values are clamped to >= the minimums, so `or` only skips None.
    temperature = (
        _coerce_temperature(getattr(req, "temperature", None))
        or _coerce_temperature(meta.get("temperature"))
        or _DEFAULT_TEMPERATURE
    )
    topk = (
        _coerce_topk(getattr(req, "topk", None))
        or _coerce_topk(meta.get("topk"))
        or _DEFAULT_TOPK
    )
    return temperature, topk


def _sampling_meta_fields(src: dict | None) -> dict:
    """Copy valid per-voice sampling defaults so import does not drop them."""
    src = src or {}
    kept: dict = {}
    temperature = _coerce_temperature(src.get("temperature"))
    if temperature is not None:
        kept["temperature"] = temperature
    topk = _coerce_topk(src.get("topk"))
    if topk is not None:
        kept["topk"] = topk
    return kept


def _clone_meta_key(clone_id: str) -> str:
    prompt_key = _clone_prompt_key(clone_id)
    if prompt_key.endswith("prompt.pt"):
        return prompt_key[: -len("prompt.pt")] + "meta.json"
    parent, _, _ = prompt_key.rpartition("/")
    return f"{parent}/meta.json" if parent else "meta.json"


def _load_clone_meta(clone_id: str) -> dict:
    """Read a clone's meta.json. Missing or unreadable sidecars yield {}."""
    key = _clone_meta_key(clone_id)
    try:
        if not _storage.exists(key):
            return {}
        parsed = json.loads(_storage.get(key).decode("utf-8"))
    except Exception as exc:
        logger.warning("clone_meta_unreadable", key=key, error=str(exc))
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _owned_by_another(companion_id: str, consumer: str | None) -> bool:
    """Whether the clone stored under ``companion_id`` records an owner other than ``consumer``. An owned clone
    answers 404 to every other caller on download, replace and delete (docs/api.md#clone-owners). A clone with no
    recorded owner (made before owners were recorded, or under ARGUS_ECHO_CLONE_INSECURE) is open to every consumer, as is
    one with no meta.json. A corrupt one fails closed by raising ``RuntimeError`` (a 500, as on XTTS). Hold ``_clone_write_lock(companion_id)``, so the answer still holds
    when the caller acts on it. A storage failure raises: it is not "no owner"."""
    key = f"voice_clones/{companion_id}/meta.json"
    if not _storage.exists(key):
        return False
    try:
        meta = json.loads(_storage.get(key).decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"corrupt clone metadata for {companion_id}") from exc
    if not isinstance(meta, dict):
        raise RuntimeError(f"clone metadata for {companion_id} must be a JSON object")
    owner = meta.get("owner")
    return owner is not None and owner != consumer


def _store_clone_objects(companion_id: str, s3_key: str, prompt_bytes: bytes, meta: dict, prompt: dict) -> None:
    """Write ``meta.json`` and ``prompt.safetensors`` and update ``_clone_cache``. Hold ``_clone_write_lock(companion_id)``.

    ``meta.json`` is written before the prompt so a failed write can never commit a prompt without its
    owner record. If ``meta.json`` fails, the prompt and ``_clone_cache`` are untouched. If the prompt
    fails, ``meta.json`` is restored to its previous bytes (or deleted when there were none) and ``_clone_cache``
    is evicted so it cannot hold a stale prompt.
    """
    meta_key = f"voice_clones/{companion_id}/meta.json"
    prev_meta = _storage.get(meta_key) if _storage.exists(meta_key) else None

    _storage.put(meta_key, json.dumps(meta).encode("utf-8"), "application/json")
    try:
        _storage.put(_prompt_object(s3_key), prompt_bytes, "application/octet-stream")
    except Exception:
        with _clone_cache_lock:
            _clone_cache.pop(s3_key, None)
        try:
            if prev_meta is not None:
                _storage.put(meta_key, prev_meta, "application/json")
            else:
                _storage.delete(meta_key)
        except Exception as rollback_exc:
            logger.warning(
                "clone_meta_rollback_failed",
                companion_id=companion_id,
                key=meta_key,
                error=str(rollback_exc),
            )
        raise

    with _clone_cache_lock:
        _clone_cache[s3_key] = prompt
        _clone_cache.move_to_end(s3_key)
        while len(_clone_cache) > _CLONE_CACHE_MAX:
            _clone_cache.popitem(last=False)


# ── Length budget (#3) ───────────────────────────────────────────────────────


# Han, kana and Hangul are written without spaces; each character is about a
# syllable aloud, so each counts as a word.
_CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
# One spoken unit each: a letter run (apostrophes kept inside, so "don't" is
# one), a single digit, a CJK character, or a symbol read as a word.
_SPOKEN_UNIT_RE = re.compile(
    rf"[{_CJK}]|(?:(?![{_CJK}])[^\W\d_])+(?:['’](?:(?![{_CJK}])[^\W\d_])+)*|\d|[$€£%&@#+=]"
)


def _word_count(text: str) -> int:
    """Spoken-word estimate. Letter runs split on any non-letter, so
    "state-of-the-art" and URLs count each part; each digit counts as a word
    ("555-123-4567" is ~10 words aloud, not 1); unspaced CJK counts per character."""
    return max(1, len(_SPOKEN_UNIT_RE.findall(text or "")))


def _max_audio_ms_for(text: str) -> float:
    """Longest audio this text may produce: a slow reading plus a pad, at most
    MISO_MAX_AUDIO_MS. Words, not characters, so numbers written out as words
    stay proportionate; digit strings count roughly one word per digit."""
    if MIN_WORDS_PER_S <= 0:
        return MAX_AUDIO_MS
    seconds = LENGTH_PAD_S + _word_count(text) / MIN_WORDS_PER_S
    return min(MAX_AUDIO_MS, seconds * 1000.0)


def _max_frames(max_audio_ms: float) -> int:
    # Same arithmetic as Generator.generate / generate_stream.
    return int(max_audio_ms / FRAME_MS)


def _frame_samples() -> int:
    return SAMPLE_RATE * FRAME_MS // 1000


def _log_if_capped(text: str, max_audio_ms: float, n_samples: int, endpoint: str) -> bool:
    """Log when a generation ran to its budget instead of ending on its own."""
    frames = round(n_samples / _frame_samples())
    if frames < _max_frames(max_audio_ms):
        return False
    logger.warning(
        "miso_generation_capped",
        endpoint=endpoint,
        words=_word_count(text),
        budget_s=round(max_audio_ms / 1000.0, 2),
        audio_s=round(n_samples / SAMPLE_RATE, 2),
        at_ceiling=max_audio_ms >= MAX_AUDIO_MS,
    )
    return True


# ── Edge fades (#5) ───────────────────────────────────────────────────────────
# The model's end-of-speech frame often lands before the last sound has
# decayed, so utterances stop dead (a click, or a clipped last word) and start
# on a step. Both paths fade the edges with the same per-sample gains, so a
# concatenated stream equals the faded /synthesise output.


def _ms_to_samples(ms: float) -> int:
    return max(0, int(round(ms * SAMPLE_RATE / 1000.0)))


def _fade_in(audio, start: int, fade_len: int):
    """Raised-cosine fade-in indexed by absolute sample position, so a stream
    can apply it chunk by chunk. Sample 0 gets gain 0."""
    import numpy as np

    if fade_len <= 0 or start >= fade_len or audio.size == 0:
        return audio
    frames = audio.shape[0] if audio.ndim > 1 else audio.size
    end = min(fade_len, start + frames)
    idx = np.arange(start, end, dtype=np.float64)
    gain = (0.5 - 0.5 * np.cos(np.pi * idx / fade_len)).astype(np.float32)
    if audio.ndim > 1:
        gain = gain[:, None]
    out = audio.copy()
    out[: end - start] *= gain
    return out


def _fade_out(audio, fade_len: int):
    """Fade the last min(len, fade_len) samples to exactly 0.

    Squared raised cosine: smooth at both ends like a plain one, but it is
    already below -24 dB over the final third, so the last ~10 ms of a 30 ms
    fade sits near silence even when speech stops at full level."""
    import numpy as np

    n = min(audio.size, fade_len)
    if n <= 0:
        return audio
    t = np.arange(1, n + 1, dtype=np.float64) / n
    gain = (((1.0 + np.cos(np.pi * t)) / 2.0) ** 2).astype(np.float32)
    out = audio.copy()
    out[-n:] *= gain
    return out


def _apply_fades(audio):
    """Fade a whole utterance in and out."""
    audio = _fade_in(audio, 0, _ms_to_samples(FADE_IN_MS))
    return _fade_out(audio, _ms_to_samples(FADE_OUT_MS))


class _EdgeFader:
    """Streaming form of _apply_fades.

    push() fades in by absolute position and holds back the last fade-out
    length of audio, since any chunk might be the last. finish() fades that tail
    out. Chunk boundaries are unchanged apart from the held-back tail."""

    def __init__(self) -> None:
        import numpy as np

        self._fade_in_len = _ms_to_samples(FADE_IN_MS)
        self._fade_out_len = _ms_to_samples(FADE_OUT_MS)
        self._emitted = 0
        self._tail = np.zeros(0, dtype=np.float32)

    def push(self, chunk):
        import numpy as np

        buf = np.concatenate([self._tail, chunk]) if self._tail.size else chunk
        cut = max(0, buf.size - self._fade_out_len)
        out, self._tail = buf[:cut], buf[cut:]
        out = _fade_in(out, self._emitted, self._fade_in_len)
        self._emitted += out.size
        return out

    def finish(self):
        import numpy as np

        tail = _fade_in(self._tail, self._emitted, self._fade_in_len)
        tail = _fade_out(tail, self._fade_out_len)
        self._emitted += tail.size
        self._tail = np.zeros(0, dtype=np.float32)
        return tail


# ── speed: time-stretch after synthesis ───────────────────────────────────────
# The contract's speed range is xAI's (Grok's): 0.7 to 1.5. Unset, non-positive or non-finite means 1.0; anything
# else outside the range is clamped to it, as Grok does. 1.0 returns the model's samples untouched.
SPEED_MIN, SPEED_MAX = 0.7, 1.5


def _effective_speed(speed) -> float:
    """The speaking-rate multiplier a request's ``speed`` asks for, within the contract's range."""
    if speed is None or not math.isfinite(speed) or speed <= 0:
        return 1.0
    return min(SPEED_MAX, max(SPEED_MIN, float(speed)))


class _TimeStretcher:
    """Pitch-preserving time-stretch (WSOLA) that works on a stream.

    Output frames of 40 ms are taken every 20 ms of output from input positions ``speed`` times as far apart, each
    shifted by up to 10 ms to the offset that best continues the previous frame, and overlap-added under a Hann
    window. Waveform-similarity overlap-add keeps the pitch and suits speech (no phase-vocoder phasiness), and needs
    only a little look-ahead, so a stream can be stretched chunk by chunk. A frame is taken only once all the input it
    may read has arrived, so the output does not depend on how the input was chunked: a stream's concatenated output
    equals one ``push`` of the whole clip. The output is ``round(len(input) / speed)`` samples long.
    """

    def __init__(self, speed: float, sample_rate: int) -> None:
        import numpy as np

        self.speed = float(speed)
        self._frame = max(4, 2 * (int(sample_rate * 0.02) // 2) * 2)  # 40 ms, even, so the hop is half of it
        self._hop = self._frame // 2  # synthesis hop
        self._tol = self._hop // 2  # search ±10 ms
        n = np.arange(self._frame)
        self._window = (0.5 - 0.5 * np.cos(2 * np.pi * n / self._frame)).astype(np.float64)  # periodic: sums to 1
        self._in = np.zeros(0, dtype=np.float64)
        self._in_base = 0  # absolute input index of self._in[0]
        self._in_total = 0
        # Output buffers grow geometrically (capacity past _out_len is zeros), so one push of a whole clip costs
        # linear time, not a copy of the whole buffer per frame.
        self._out = np.zeros(0, dtype=np.float64)
        self._wsum = np.zeros(0, dtype=np.float64)
        self._out_len = 0  # samples of self._out written to
        self._out_base = 0  # absolute output index of self._out[0]
        self._k = 0  # next frame
        self._prev = None  # input position of the previous frame

    def _available(self, end: int) -> bool:
        return end <= self._in_base + self._in.size

    def _take(self, start: int, length: int):
        lo = start - self._in_base
        return self._in[lo : lo + length]

    def _next_frame(self) -> bool:
        """Overlap-add frame ``self._k`` if its input has arrived. False when it has to wait."""
        import numpy as np

        nominal = int(round(self._k * self._hop * self.speed))
        if self._prev is None:
            pos = nominal
            if not self._available(pos + self._frame):
                return False
        else:
            ref_start = self._prev + self._hop
            lo = max(0, nominal - self._tol)
            hi = nominal + self._tol
            if not self._available(max(ref_start, hi) + self._frame):
                return False
            ref = self._take(ref_start, self._frame)
            seg = self._take(lo, hi - lo + self._frame)
            score = np.correlate(seg, ref, mode="valid")
            pos = lo + int(np.argmax(score))
        self._prev = pos
        start = self._k * self._hop - self._out_base
        end = start + self._frame
        if end > self._out.size:
            grown = max(end, 2 * self._out.size)
            self._out = np.concatenate([self._out, np.zeros(grown - self._out.size)])
            self._wsum = np.concatenate([self._wsum, np.zeros(grown - self._wsum.size)])
        self._out_len = max(self._out_len, end)
        self._out[start : start + self._frame] += self._window * self._take(pos, self._frame)
        self._wsum[start : start + self._frame] += self._window
        self._k += 1
        return True

    def _emit(self, upto: int):
        """Finished output up to absolute output index ``upto``, normalised by the window sum."""
        import numpy as np

        n = max(0, min(upto - self._out_base, self._out_len))
        out, wsum = self._out[:n], self._wsum[:n]
        done = np.divide(out, wsum, out=np.zeros_like(out), where=wsum > 1e-6).astype(np.float32)
        self._out, self._wsum = self._out[n:], self._wsum[n:]
        self._out_len -= n
        self._out_base += n
        # Input before the next frame's earliest read is never needed again.
        keep_from = min(int(round(self._k * self._hop * self.speed)) - self._tol, (self._prev or 0) + self._hop)
        drop = max(0, min(keep_from - self._in_base, self._in.size))
        self._in = self._in[drop:]
        self._in_base += drop
        return done

    def push(self, chunk):
        """Stretch the next chunk of input; returns the output now final (possibly empty)."""
        import numpy as np

        chunk = np.asarray(chunk, dtype=np.float64).reshape(-1)
        self._in = np.concatenate([self._in, chunk])
        self._in_total += chunk.size
        while self._next_frame():
            pass
        # Samples before frame k's start have every contribution they will get.
        return self._emit(self._k * self._hop)

    def finish(self):
        """The rest of the output, once the input has ended."""
        import numpy as np

        total = int(round(self._in_total / self.speed))
        self._in = np.concatenate([self._in, np.zeros(2 * self._frame + int(self._hop * self.speed) + 2)])
        while self._k * self._hop < total and self._next_frame():
            pass
        return self._emit(total)


def _time_stretch(audio, speed: float, sample_rate: int):
    """``audio`` played ``speed`` times as fast, pitch kept. Returns ``audio`` itself at 1.0."""
    if speed == 1.0:
        return audio
    import numpy as np

    stretcher = _TimeStretcher(speed, sample_rate)
    return np.concatenate([stretcher.push(audio), stretcher.finish()])


# ── Request context (#4) ──────────────────────────────────────────────────────
# A client may send back its previous utterance(s) (text + the audio Miso
# returned) so the next sentence keeps the same delivery. Stateless: nothing is
# kept between requests. Order is [clone reference, *request context], and
# when the prompt would not fit, the oldest request segments are dropped first.

# Context audio far outside [-1, 1] means the client sent the wrong format
# (e.g. s16 bytes), not quiet or slightly hot speech.
_CONTEXT_MAX_ABS = 4.0


def _decode_context_audio(b64: str, index: int):
    """base64 pcm_f32le (24 kHz mono) → float32 numpy array, or ValueError."""
    import base64
    import binascii

    import numpy as np

    where = f"context[{index}].audio"
    max_samples = int(CONTEXT_MAX_SECONDS * SAMPLE_RATE)
    # Line-wrapped base64 (MIME style, `base64` CLI) is still valid input.
    b64 = "".join((b64 or "").split())
    # Refuse oversized payloads before decoding them.
    if len(b64 or "") > 4 * math.ceil(max_samples * 4 / 3) + 16:
        raise ValueError(f"{where} is longer than {CONTEXT_MAX_SECONDS:g} s")
    try:
        raw = base64.b64decode(b64 or "", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{where} is not valid base64: {exc}") from exc
    if not raw:
        raise ValueError(f"{where} is empty")
    if len(raw) % 4:
        raise ValueError(f"{where} must be pcm_f32le (a multiple of 4 bytes); got {len(raw)} bytes")
    samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{where} contains NaN or infinite samples")
    if float(np.max(np.abs(samples))) > _CONTEXT_MAX_ABS:
        raise ValueError(f"{where} is out of range; expected pcm_f32le 24 kHz mono in [-1, 1]")
    return samples


def _request_context_segments(req, speaker: int) -> list:
    """Validate and decode req.context into Segments with the request's speaker."""
    items = getattr(req, "context", None) or []
    if not items:
        return []
    if len(items) > CONTEXT_MAX_SEGMENTS:
        raise ValueError(f"context allows at most {CONTEXT_MAX_SEGMENTS} segments; got {len(items)}")

    import torch
    from generator import Segment

    max_samples = int(CONTEXT_MAX_SECONDS * SAMPLE_RATE)
    total = 0
    segments = []
    for index, item in enumerate(items):
        text = (item.text or "").strip()
        if not text:
            raise ValueError(f"context[{index}].text is required")
        samples = _decode_context_audio(item.audio, index)
        if samples.size == 0:
            raise ValueError(f"context[{index}].audio is empty")
        total += samples.size
        if total > max_samples:
            raise ValueError(f"context audio totals more than {CONTEXT_MAX_SECONDS:g} s")
        segments.append(Segment(speaker=speaker, text=text, audio=torch.from_numpy(samples)))
    return segments


def _text_token_count(generator, text: str, speaker: int) -> int:
    """Prompt length of a text segment, as Generator._tokenize_text_segment builds it."""
    return len(generator._text_tokenizer.encode(f"[{speaker}] {text.lstrip()}"))


def _segment_prompt_len(segment, generator) -> int:
    # Text tokens, one frame per started 80 ms of audio, plus the audio EOS frame.
    frames = math.ceil(int(segment.audio.shape[-1]) / _frame_samples())
    return _text_token_count(generator, segment.text, segment.speaker) + frames + 1


def _fit_context(base: list, extra: list, text: str, speaker: int, max_audio_ms: float, generator) -> list:
    """Return base + as many of the newest ``extra`` segments as fit the prompt.

    The prompt must stay below max_seq_len minus the generation budget. ``base``
    (the clone reference) is never dropped; ``extra`` loses its oldest first."""
    # Generator.generate / generate_stream hard-code max_seq_len = 2048.
    max_seq_len = int(getattr(generator, "max_seq_len", 2048))
    limit = max_seq_len - _max_frames(max_audio_ms) - CONTEXT_TOKEN_MARGIN
    used = sum(_segment_prompt_len(s, generator) for s in base) + _text_token_count(generator, text, speaker)
    if used >= limit:
        # Same check Generator makes, raised here (with or without ``extra``) so
        # /synthesise/stream answers 422 instead of a 200 with an empty body.
        raise ValueError(f"voice reference and text are too long for the prompt ({used} >= {limit} tokens)")
    if not extra:
        return base
    lengths = [_segment_prompt_len(s, generator) for s in extra]
    kept = list(extra)
    while kept and used + sum(lengths) >= limit:
        kept.pop(0)
        lengths.pop(0)
    if len(kept) < len(extra):
        logger.warning(
            "miso_context_trimmed",
            dropped=len(extra) - len(kept),
            kept=len(kept),
            prompt_tokens=used + sum(lengths),
            limit=limit,
        )
    return base + kept


def _load_clone_for(clone_id: str, consumer):
    """A clone's (prompt, meta.json) for a synthesis caller: the owner check and the load, as one step under the
    clone's write lock. /clone-voice and /clones/import hold that lock while they write the prompt, its owner and
    the cache entry, so the prompt returned here is the one whose owner was checked. The route's earlier
    _clone_refused() answers before the model loads, but a clone re-created or imported after it has a new owner.
    Refused as a missing clone is (docs/api.md#clone-owners)."""
    companion_id = _clone_prompt_key(clone_id).split("/")[1]
    with _clone_write_lock(companion_id):
        if _owned_by_another(companion_id, consumer):
            logger.warning("clone_synthesis_refused", voice_clone_id=companion_id)
            raise ValueError(f"Voice clone not found: {clone_id}")
        return _load_clone(clone_id), _load_clone_meta(clone_id)


def _resolve_context(req, consumer=None):
    """Return (speaker_id, context, voice_meta) for a synthesis request.

    With a voice_clone_id we build a one-shot conditioning Segment from the
    stored reference (audio + transcript); otherwise context is empty and we use
    the requested/default integer speaker. voice_meta is the clone's meta.json
    (or {}) so callers can apply per-voice sampling defaults such as temperature.

    *consumer* is the caller's ARGUS_ECHO_CLONE_TOKENS name (None for no bearer): an owned clone is loaded only for its
    owner, checked as the prompt is read (_load_clone_for). There is no way past the check: a caller that passes
    no consumer is the caller with no bearer, and gets no owned clone.
    """
    from generator import Segment

    clone_id = getattr(req, "voice_clone_id", None)
    if clone_id:
        prompt, voice_meta = _load_clone_for(clone_id, consumer)
        import torch

        ref_audio = prompt["ref_audio"]
        if not isinstance(ref_audio, torch.Tensor):
            ref_audio = torch.tensor(ref_audio)
        ref_audio = ref_audio.to(torch.float32).flatten()
        speaker = _prompt_int(prompt.get("speaker", DEFAULT_SPEAKER), "speaker")
        ref_text = prompt.get("ref_text", "") or ""
        return speaker, [Segment(speaker=speaker, text=ref_text, audio=ref_audio)], voice_meta

    speaker = DEFAULT_SPEAKER
    raw_spk = getattr(req, "speaker", None)
    if raw_spk:
        try:
            speaker = int(str(raw_spk).strip())
        except (TypeError, ValueError):
            raise ValueError(
                f"Miso speakers are integer ids; got {raw_spk!r}. Use a voice_clone_id for custom voices."
            )
    return speaker, [], {}


def _prepare_generation(req, consumer=None):
    """Resolve speaker, context, temperature/top-k and the length budget.

    Returns (speaker, context, temperature, topk, max_audio_ms). Raises
    ValueError (→ 422) for a bad clone, speaker or request context, and for an
    owned clone when *consumer* (the routes pass the caller's) is not its owner; left out, it is nobody's."""
    speaker, context, voice_meta = _resolve_context(req, consumer)
    temperature, topk = _sampling_params(req, voice_meta)
    max_audio_ms = _max_audio_ms_for(req.text)
    extra = _request_context_segments(req, speaker)
    context = _fit_context(context, extra, req.text, speaker, max_audio_ms, _mgr.generator)
    logger.info(
        "miso_sampling",
        temperature=temperature,
        topk=topk,
        voice_clone_id=getattr(req, "voice_clone_id", None),
        max_audio_s=round(max_audio_ms / 1000.0, 2),
        request_context=len(extra),
    )
    return speaker, context, temperature, topk, max_audio_ms


def _load_audio_24k_mono(path: str):
    """Load any audio file to a 1-D float32 torch tensor at 24 kHz mono."""
    import torch
    import torchaudio
    import torchaudio.functional as AF

    wav, sr = torchaudio.load(path)  # (channels, samples)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        wav = AF.resample(wav, sr, SAMPLE_RATE)
    return wav.squeeze(0).to(torch.float32).contiguous()


def _padded_speech_spans(timestamps: list[dict], pad: float, sr: int, total: int) -> list[tuple[int, int]]:
    """Speech timestamps (seconds) → sample spans widened by ``pad`` seconds,
    with overlapping spans merged. Silero allows gaps shorter than two pads,
    and slicing overlapping spans would repeat the audio between them."""
    spans: list[list[int]] = []
    for t in sorted(timestamps, key=lambda t: t["start"]):
        a = max(0, int((t["start"] - pad) * sr))
        b = min(total, int((t["end"] + pad) * sr))
        if b <= a:
            continue
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return [(a, b) for a, b in spans]


def _preprocess_reference(path: str) -> tuple["object", dict]:
    """Standardise a reference clip for cloning: mono → 24 kHz → DC removal →
    high-pass → VAD trim → length cap → peak/loudness guard. Returns
    (samples_tensor_24k, report). Degrades gracefully per stage."""
    import numpy as np
    import torch
    import torchaudio.functional as AF

    report: dict = {"applied": [], "warnings": []}
    samples = _load_audio_24k_mono(path)
    sr = SAMPLE_RATE
    report["original_seconds"] = round(samples.shape[-1] / sr, 2)
    report["applied"].append("mono+24k")

    samples = samples - samples.mean()
    samples = AF.highpass_biquad(samples.unsqueeze(0), sr, 85.0).squeeze(0)
    report["applied"].append("highpass85")

    if REF_PREPROCESS:
        try:
            from silero_vad import get_speech_timestamps

            model = _get_vad_model()
            vad_wav = AF.resample(samples.unsqueeze(0), sr, 16000).squeeze(0)
            ts = get_speech_timestamps(vad_wav, model, sampling_rate=16000, return_seconds=True)
            if ts:
                segs = [samples[a:b] for a, b in _padded_speech_spans(ts, 0.1, sr, samples.shape[-1])]
                if segs:
                    samples = torch.cat(segs)
                    report["applied"].append("vad_trim")
            else:
                report["warnings"].append("vad_no_speech")
        except Exception as exc:
            report["warnings"].append(f"vad_failed:{exc}")

    max_samps = int(REF_MAX_SECONDS * sr)
    if samples.shape[-1] > max_samps:
        samples = samples[:max_samps]
        report["applied"].append(f"capped{int(REF_MAX_SECONDS)}s")

    audio_np = samples.numpy().astype(np.float32)
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        loud_in = meter.integrated_loudness(audio_np)
        if np.isfinite(loud_in):
            normed = pyln.normalize.loudness(audio_np, loud_in, -23.0)
            peak = float(np.max(np.abs(normed))) if normed.size else 0.0
            if peak > 0.99:
                normed = normed * (0.99 / peak)
            audio_np = normed.astype(np.float32)
            report["applied"].append("lufs_norm")
    except Exception as exc:
        report["warnings"].append(f"lufs_failed:{exc}")
        peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
        if peak > 0:
            audio_np = (audio_np * (0.97 / peak)).astype(np.float32)
            report["applied"].append("peak_norm")

    report["kept_seconds"] = round(len(audio_np) / sr, 2)
    return torch.from_numpy(audio_np), report


_vad_model = None


def _get_vad_model():
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad

        _vad_model = load_silero_vad()
    return _vad_model


def _ref_wav_bytes(ref_audio) -> bytes:
    """The stored reference tensor as a WAV file, for the transcriber."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, _to_numpy_audio(ref_audio), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class STTError(Exception):
    """The STT engine could not transcribe a clone reference. Carries the HTTP answer for /clone-voice."""

    def __init__(self, message: str, status: int = 502, retry_after: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

    def response(self) -> JSONResponse:
        headers = {"Retry-After": self.retry_after} if self.retry_after else None
        return JSONResponse(status_code=self.status, content={"error": str(self)}, headers=headers)


def _stt_upstream_error(r) -> str:
    try:
        body = r.json()
    except ValueError:
        return r.text[:200]
    if isinstance(body, dict):
        return str(body.get("error") or body.get("detail") or body)[:200]
    return str(body)[:200]


_stt_token_refusal_logged = False


def _stt_auth_headers() -> dict[str, str]:
    """Bearer header for MISO_STT_URL when MISO_STT_TOKEN or ARGUS_ECHO_API_TOKEN is set. Never crosses plain http
    to a host that is neither loopback nor listed in ARGUS_PLAIN_HTTP_KEY_HOSTS (argus-cortex's rule)."""
    global _stt_token_refusal_logged
    token = (suite_settings.get("MISO_STT_TOKEN") or _caller_token()).strip()
    if not token:
        return {}
    if host := plaintext_credential_host(STT_URL):
        if not _stt_token_refusal_logged:
            _stt_token_refusal_logged = True
            logger.error(
                "stt_token_refused_plain_http",
                host=host,
                hint="use https, or add the host to ARGUS_PLAIN_HTTP_KEY_HOSTS",
            )
        return {}
    return {"Authorization": f"Bearer {token}"}


def _transcribe_clips(pieces: list, language: str) -> tuple[str, dict]:
    """Transcribe each clip's stored audio on MISO_STT_URL, in clip order.

    Returns the joined transcript and what to record about it in meta.json.
    Raises STTError on any failure, and when every clip comes back empty: a
    clone that silently lost its transcript is worse than a refused one.
    """
    import httpx

    texts: list[str] = []
    info: dict = {"language": language}
    headers = _stt_auth_headers()
    try:
        with httpx.Client(base_url=STT_URL, timeout=STT_TIMEOUT_S, transport=_STT_TRANSPORT) as client:
            for i, piece in enumerate(pieces):
                files = {"audio": (f"clip{i}.wav", _ref_wav_bytes(piece), "audio/wav")}
                r = client.post("/transcribe", files=files, data={"language": language}, headers=headers)
                if r.status_code == 503:
                    raise STTError(
                        f"Speech-to-text engine busy or loading: {_stt_upstream_error(r)}",
                        status=503,
                        retry_after=r.headers.get("Retry-After") or "5",
                    )
                if r.status_code != 200:
                    raise STTError(
                        f"Speech-to-text engine answered {r.status_code} for clip {i}: {_stt_upstream_error(r)}"
                    )
                try:
                    body = r.json()
                except ValueError:
                    body = None
                if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                    raise STTError(f"Speech-to-text engine returned no transcript for clip {i}")
                texts.append(body["text"].strip())
                for key in ("engine", "model"):  # recorded when the STT engine names them
                    if isinstance(body.get(key), str) and body[key]:
                        info[key] = body[key]
    except httpx.TimeoutException as exc:
        raise STTError(
            f"Speech-to-text engine timed out after {STT_TIMEOUT_S:g} s (MISO_STT_TIMEOUT_S)", status=504
        ) from exc
    except httpx.HTTPError as exc:
        raise STTError(f"Speech-to-text engine unreachable: {exc}", status=503, retry_after="5") from exc
    text = " ".join(t for t in texts if t)
    if not text:
        raise STTError("Speech-to-text engine returned an empty transcript for every clip; send reference_text")
    return text, info


def _stored_clip_pieces(ref_audio, lengths: list[int], min_samples: int) -> list:
    """Split the stored (joined, capped) reference back into its clips, so each
    transcript matches audio Miso actually keeps. A clip the cap cut to under
    ``min_samples`` is left out: a word fragment only invites a made-up transcript."""
    pieces = []
    start = 0
    total = ref_audio.shape[-1]
    for n in lengths:
        end = min(start + n, total)
        if end - start >= min_samples:
            pieces.append(ref_audio[start:end])
        start += n
        if start >= total:
            break
    return pieces


# ── App + request models ──────────────────────────────────────────────────────


def _is_stuck(busy: Optional[dict]) -> bool:
    return bool(busy) and busy["busy_s"] > STUCK_AFTER_S


async def _stuck_watchdog() -> None:
    """Exit when the GPU lock has been held past any possible generation.

    A thread stuck inside the model can't be stopped from Python, and Docker
    does not restart a container for being unhealthy, so leaving the process is
    the only way back: `restart: unless-stopped` starts a fresh one."""
    import sys

    while True:
        await asyncio.sleep(STUCK_CHECK_S)
        busy = _mgr.busy_info()
        if not _is_stuck(busy):
            continue
        logger.error("miso_stuck", **busy, stuck_after_s=STUCK_AFTER_S, exiting=STUCK_EXIT)
        if STUCK_EXIT:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(70)  # EX_SOFTWARE; skips shutdown, which would wait on the lock


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Registers gpu-tenant.yaml with argus-iris when ARGUS_GPU_BROKER_URL is set (a no-op otherwise), renews it, and
    # signs off on the way out. It never blocks startup or fails on the broker's account.
    async with aregistered(coordinator_from_env()):
        if PRELOAD:
            try:
                await _mgr.ensure_ready()
            except Exception:
                logger.warning("preload_failed", hint="the first request retries the load; /health shows the error", exc_info=True)
        watchdog = asyncio.create_task(_stuck_watchdog())
        yield
        watchdog.cancel()
        await _mgr.unload()


# Routes that already take ARGUS_ADMIN_TOKEN or ARGUS_ECHO_CLONE_TOKENS keep that check.
_CALLER_EXEMPT = frozenset({
    "/admin/evict",
    "/admin/unload",
    "/admin/wake",
    "/clone-voice",
    "/clones/import",
    "/clones/{companion_id}",
})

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

app = FastAPI(title="Voice Stack — Miso TTS 8B", version="1.0.0", lifespan=lifespan, dependencies=[Depends(_require_caller)])


class _BodyOverCap(Exception):
    pass


class _UploadBodyCap:
    """Pure-ASGI guard for the upload routes (smk762/voluptas#30).

    A Content-Length over the route's cap is 413 before the body is read, so
    the multipart parser never runs and nothing is spooled. A chunked body is
    counted as it streams; once over the cap the parser's next read fails, so
    at most the cap reaches disk, and whatever the app would answer is
    replaced by the 413. A malformed Content-Length is 400."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        cap_for = _UPLOAD_BODY_CAPS.get(scope.get("path", "")) if scope["type"] == "http" else None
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
        seen = 0
        over = False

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

        try:
            await self.app(scope, counted, guarded)
        except _BodyOverCap:
            pass
        if over:
            await self._refuse(scope, receive, send, cap)

    @staticmethod
    async def _bad_length(scope, receive, send, error: str):
        # Closed like the 413: the body is unread and its length unknown, so what follows on the socket can't be
        # told from the next request.
        await JSONResponse({"error": error}, 400, headers={"Connection": "close"})(scope, receive, send)

    @staticmethod
    async def _refuse(scope, receive, send, cap):
        logger.warning("upload_body_too_large", path=scope.get("path"), cap_bytes=cap)
        body = {"error": f"upload is larger than {cap} bytes"}
        await JSONResponse(body, 413, headers={"Connection": "close"})(scope, receive, send)


app.add_middleware(_UploadBodyCap)


class ContextSegment(BaseModel):
    text: str
    # base64 pcm_f32le, 24 kHz mono: the bytes /synthesise/stream returned.
    audio: str


class SynthesiseRequest(BaseModel):
    text: str
    voice_clone_id: Optional[str] = None
    speaker: Optional[str] = None
    voice_description: Optional[str] = None  # unused by Miso; accepted for compat
    instruction: Optional[str] = None        # unused by Miso; accepted for compat
    emotion: str = "neutral"                  # unused by Miso; accepted for compat
    language: str = Field(default="en")
    # Speaking rate, time-stretched after synthesis: 0.7 to 1.5, clamped (see _effective_speed).
    speed: Optional[float] = None
    device: Optional[str] = None             # XTTS-only ("cpu"); unused by Miso, accepted for compat
    # None → clone meta.json (when present) → MISO_TEMPERATURE / MISO_TOPK.
    temperature: Optional[float] = Field(default=None, allow_inf_nan=False)
    # 0 and negative crash or disable top-k. Larger than the codebook is clamped in sample_topk.
    topk: Optional[int] = Field(default=None, ge=1)
    # Previous utterance(s), oldest first, placed after the clone's reference.
    # Omitted → behaviour is unchanged.
    context: Optional[list[ContextSegment]] = None
    # Seeds the sampler (python, numpy, torch CPU and CUDA) before generation. Generation runs one at a time under
    # the GPU lock, so nothing else draws from the RNG in between. See docs/api.md for what it makes reproducible.
    seed: Optional[int] = Field(default=None, ge=0, le=SEED_MAX)


def _seed_rngs(seed: Optional[int]) -> None:
    """Seed every RNG generation can draw from (``torch.manual_seed`` seeds the CPU generator and every CUDA
    device's). Called in the generation thread, under the GPU lock. No-op for None."""
    if seed is None:
        return
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_numpy_audio(audio):
    """Generator output tensor → 1-D float32 numpy array."""
    import numpy as np

    arr = audio.detach().cpu()
    if hasattr(arr, "to_dense"):
        arr = arr.to_dense()
    # NumPy has no bfloat16; Miso's default load dtype is bfloat16, and decode can keep it.
    if hasattr(arr, "float"):
        arr = arr.float()
    return np.asarray(arr, dtype=np.float32).flatten()


def _generate_audio(req: SynthesiseRequest, prepared=None):
    """Blocking generation → 1-D float32 numpy array @ SAMPLE_RATE, faded in
    and out. Caller holds the generation lock. ``prepared`` is a precomputed
    _prepare_generation()."""
    speaker, context, temperature, topk, max_audio_ms = prepared or _prepare_generation(req)
    _seed_rngs(req.seed)
    audio = _mgr.generator.generate(
        text=req.text,
        speaker=speaker,
        context=context,
        max_audio_length_ms=max_audio_ms,
        temperature=temperature,
        topk=topk,
    )
    data = _to_numpy_audio(audio)
    _log_if_capped(req.text, max_audio_ms, data.size, "synthesise")
    return _apply_fades(_time_stretch(data, _effective_speed(req.speed), SAMPLE_RATE))


def _generate_stream_chunks(req: SynthesiseRequest, stop, prepared=None):
    """Blocking generator → yields 1-D float32 numpy arrays @ SAMPLE_RATE as the
    model produces them (incremental Mimi decode). Caller holds the generation
    lock for the entire iteration. ``stop`` is a threading.Event used to abort
    early (e.g. client disconnect)."""
    speaker, context, temperature, topk, max_audio_ms = prepared or _prepare_generation(req)
    _seed_rngs(req.seed)
    fader = _EdgeFader()
    speed = _effective_speed(req.speed)
    stretcher = _TimeStretcher(speed, SAMPLE_RATE) if speed != 1.0 else None
    raw_samples = 0
    for audio in _mgr.generator.generate_stream(
        text=req.text,
        speaker=speaker,
        context=context,
        max_audio_length_ms=max_audio_ms,
        temperature=temperature,
        topk=topk,
        first_chunk_frames=STREAM_FIRST_FRAMES,
        decode_chunk_frames=STREAM_DECODE_FRAMES,
    ):
        data = _to_numpy_audio(audio)
        raw_samples += data.size
        out = fader.push(stretcher.push(data) if stretcher else data)
        if out.size:
            yield out
        if stop.is_set():
            return
    _log_if_capped(req.text, max_audio_ms, raw_samples, "stream")
    if stretcher:
        out = fader.push(stretcher.finish())
        if out.size:
            yield out
    tail = fader.finish()
    if tail.size:
        yield tail


# ── POST /synthesise ──────────────────────────────────────────────────────────


def _busy_response() -> JSONResponse:
    if _mgr.busy_info() is None and not _mgr._ready_for_generation():
        # acquire_gen() refused because the model was unloaded/demoted after
        # ensure_ready(); a retry reloads it.
        return JSONResponse(
            status_code=503,
            content={"error": "Model was unloaded while the request waited; retry", "model_state": _mgr.state.value},
            headers={"Retry-After": "1"},
        )
    return JSONResponse(
        status_code=503,
        content={"error": "TTS busy: another generation holds the GPU", "holder": _mgr.busy_info()},
        headers={"Retry-After": "5"},
    )


def _oom_response(what: str, exc: BaseException) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"error": f"GPU OOM while {what}", "detail": str(exc), "gpu": _gpu_memory_info()},
        headers={"Retry-After": str(OOM_RETRY_AFTER_S)},
    )


def _load_failed_response(exc: BaseException) -> JSONResponse:
    """503 for ensure_ready() failing; an OOM gets Retry-After (nothing stays loaded)."""
    if getattr(exc, "oom", False) or _is_oom(exc):
        return _oom_response("loading the model", exc)
    return JSONResponse(status_code=503, content={"error": f"Model load failed: {exc}"})


def _bearer_consumer(header: str | None) -> str | None:
    """The ARGUS_ECHO_CLONE_TOKENS consumer whose token ``header`` carries, or None (no token, a wrong one, none configured).
    Every token is compared, so the time taken doesn't say which one matched."""
    consumer = None
    for name, token in _clone_tokens():
        if check_bearer(header, token) and consumer is None:
            consumer = name
    return consumer


def _clone_refused(clone_id: str | None, header: str | None) -> JSONResponse | None:
    """Refuse synthesis in an owned clone's voice to every caller but its owner (docs/api.md#clone-owners): the
    owner's ARGUS_ECHO_CLONE_TOKENS bearer is required. The answer is the one a missing clone gets (422 "not found"), so
    it doesn't say the clone exists. A clone with no recorded owner stays open to every caller."""
    if not clone_id:
        return None
    try:
        companion_id = _clone_prompt_key(clone_id).split("/")[1]
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    if _owned_by_another(companion_id, _bearer_consumer(header)):
        logger.warning("clone_synthesis_refused", voice_clone_id=companion_id)
        return JSONResponse(status_code=422, content={"error": f"Voice clone not found: {clone_id}"})
    return None


@app.post("/synthesise")
async def synthesise(req: SynthesiseRequest, request: Request = None):
    """Generate speech, store the WAV, return its URL (XTTS-compatible shape)."""
    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Model still loading"})
    if not (req.text or "").strip():
        return JSONResponse(status_code=422, content={"error": "text is required"})
    if (refused := _language_refused(req.language)) is not None:
        return refused
    auth = request.headers.get("authorization") if request is not None else None
    if (refused := await asyncio.to_thread(_clone_refused, req.voice_clone_id, auth)) is not None:
        return refused

    # In flight from here until run_locked() owns the GPU lock: the idle
    # evict must not unload the model under _prepare_generation().
    async with _mgr.hold():
        try:
            await _mgr.ensure_ready()
        except Exception as exc:
            return _load_failed_response(exc)

        job_id = str(uuid.uuid4())
        t0 = time.monotonic()
        try:
            # Clone/meta storage I/O happens before taking the single-GPU lock.
            prepared = await asyncio.to_thread(_prepare_generation, req, _bearer_consumer(auth))
            if not await _mgr.acquire_gen(job_id, "synthesise", voice_clone_id=req.voice_clone_id):
                return _busy_response()
            fut = _mgr.run_locked(_generate_audio, req, prepared)
            limit_s = _generation_deadline_s(prepared[4])
            done, _ = await asyncio.wait({fut}, timeout=limit_s)
            if not done:
                # generate() can't be interrupted; the lock stays with the thread
                # until it returns, and /health reports it if it never does.
                logger.error("miso_generation_timeout", request_id=job_id, endpoint="synthesise", limit_s=round(limit_s, 1))
                return JSONResponse(status_code=504, content={"error": f"TTS generation timed out after {limit_s:.0f} s"})
            audio_data = fut.result()
        except ValueError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})
        except RuntimeError as exc:
            if _is_oom(exc):
                return _oom_response("generating", exc)
            if "cuda" in str(exc).lower():
                logger.error("miso_generation_cuda_error", error=str(exc), exc_info=True)
                return JSONResponse(status_code=503, content={"error": "GPU error", "detail": str(exc), "gpu": _gpu_memory_info()})
            logger.error("miso_generation_failed", error=str(exc), exc_info=True)
            return JSONResponse(status_code=500, content={"error": f"TTS generation failed: {exc}"})
        except Exception as exc:
            logger.error("miso_generation_failed", error=str(exc), exc_info=True)
            return JSONResponse(status_code=500, content={"error": f"TTS generation failed: {exc}"})

    import soundfile as sf

    duration = len(audio_data) / SAMPLE_RATE
    try:
        buf = io.BytesIO()
        await asyncio.to_thread(sf.write, buf, audio_data, SAMPLE_RATE, format="WAV")
        wav_bytes = buf.getvalue()
    except Exception as exc:
        logger.error("miso_wav_encode_failed", job_id=job_id, error=str(exc), exc_info=True)
        return JSONResponse(status_code=500, content={"error": f"Failed to encode WAV audio: {exc}"})

    s3_key = f"{_MEDIA_PREFIX}/voice/{job_id}.wav"
    try:
        audio_url = await asyncio.to_thread(_storage.put, s3_key, wav_bytes, "audio/wav")
    except Exception as exc:
        logger.error("miso_storage_put_failed", job_id=job_id, key=s3_key, error=str(exc), exc_info=True)
        return JSONResponse(status_code=503, content={"error": f"Failed to store audio: {exc}"})

    logger.info(
        "miso_synthesised", job_id=job_id, duration=round(duration, 2),
        total_s=round(time.monotonic() - t0, 2),
        rtf=round((time.monotonic() - t0) / duration, 2) if duration else None,
    )
    return {
        "audio_url": audio_url,
        "duration": duration,
        "duration_seconds": round(duration, 3),
        "format": "wav",
        "seed": req.seed,
        "engine": "miso",
        "model": MODEL_SOURCE,
        "clone": req.voice_clone_id or None,
        "renderer": "local",
    }


# ── POST /synthesise/stream ───────────────────────────────────────────────────


class StreamAborted(RuntimeError):
    """A /synthesise/stream body that ended before the utterance was complete."""


class _PCMStreamResponse(StreamingResponse):
    """A stream that sets *stop* however the response ends: finished, failed, cancelled, or before its body was
    iterated at all (the client gone while the headers went out). The body generator's own ``finally`` never runs
    in that last case, and without *stop* the producer would hold the GPU lock for the stall timeout."""

    def __init__(self, content, stop: threading.Event, **kwargs):
        super().__init__(content, **kwargs)
        self._stop = stop

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._stop.set()


@app.post("/synthesise/stream")
async def synthesise_stream(req: SynthesiseRequest, request: Request = None):
    """Stream raw 24 kHz mono float32 PCM (pcm_f32le) with low first-byte latency.

    Instead of decoding the whole clip up front, Mimi frames are decoded
    incrementally (see ``Generator.generate_stream``) and emitted as soon as they
    are produced, so first-byte latency is ~``MISO_STREAM_FIRST_FRAMES`` × 80 ms
    of generation rather than the full clip. Byte layout (pcm_f32le, mono, 24 kHz)
    is identical to the XTTS sidecar, so the Wyoming bridge and browser live
    playback path are unchanged.

    The utterance is faded in and out. The last MISO_FADE_OUT_MS of each chunk
    is held back until the next chunk arrives or the stream ends, so the
    concatenated stream equals the faded /synthesise audio.

    ``context`` (optional) is a list of previous utterances: their text plus
    the base64 of the bytes this endpoint returned for them.

    A stream that fails after the 200 headers (a generation error, the
    generation deadline, or no chunk within MISO_STREAM_CHUNK_TIMEOUT_S) is
    aborted: the connection closes without the chunked body's terminator, so a
    client sees an incomplete response, never a clean EOF on truncated audio
    (which it might otherwise send back as ``context``).
    """
    import threading

    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Model still loading"})
    if not (req.text or "").strip():
        return JSONResponse(status_code=422, content={"error": "text is required"})
    if (refused := _language_refused(req.language)) is not None:
        return refused
    auth = request.headers.get("authorization") if request is not None else None
    if (refused := await asyncio.to_thread(_clone_refused, req.voice_clone_id, auth)) is not None:
        return refused

    # In flight until run_locked() owns the GPU lock (see /synthesise).
    async with _mgr.hold():
        try:
            await _mgr.ensure_ready()
        except Exception as exc:
            return _load_failed_response(exc)

        # Resolve clone/speaker/sampling up front so a bad voice_clone_id or speaker
        # is a 422, not a 200 with an empty body.
        try:
            prepared = await asyncio.to_thread(_prepare_generation, req, _bearer_consumer(auth))
        except ValueError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})
        except Exception as exc:  # clone storage I/O, model unloaded mid-request
            logger.error("miso_stream_prepare_failed", error=str(exc), exc_info=True)
            return JSONResponse(status_code=500, content={"error": f"TTS preparation failed: {exc}"})

        # The GPU lock belongs to the producer thread: run_locked() releases it when
        # the producer returns. It used to be released in body_iter's finally, but a
        # client disconnect cancels body_iter inside an anyio cancel scope that
        # re-cancels every await, so that cleanup could be cut short and leak the
        # lock for good (#9). Between chunks the producer checks `stop` and a
        # deadline, and it gives up on a client that stops reading. A step that hangs
        # inside the model reaches no check and keeps the lock: _stuck_watchdog()
        # exits the process for that (MISO_STUCK_EXIT).
        request_id = str(uuid.uuid4())
        if not await _mgr.acquire_gen(request_id, "stream", voice_clone_id=req.voice_clone_id):
            return _busy_response()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        stop = threading.Event()
        producer_done = threading.Event()  # set when _producer returns, however it ends
        SENTINEL = object()
        limit_s = _generation_deadline_s(prepared[4])
        deadline = time.monotonic() + limit_s

        def _offer(item) -> bool:
            """Hand an item to the consumer. False → stop generating.

            Blocks while the queue is full (backpressure), but never for ever: it
            gives up once the stream is stopped or the client takes nothing for
            MISO_STREAM_STALL_S."""
            put = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
            since = time.monotonic()
            while True:
                try:
                    put.result(timeout=0.25)
                    return True
                except concurrent.futures.TimeoutError:
                    if stop.is_set():
                        put.cancel()
                        return False
                    if time.monotonic() - since >= STREAM_STALL_S:
                        put.cancel()
                        logger.warning("miso_stream_stalled", request_id=request_id, stalled_s=STREAM_STALL_S)
                        return False

        def _producer():
            try:
                with contextlib.closing(_generate_stream_chunks(req, stop, prepared)) as chunks:
                    for chunk in chunks:
                        if stop.is_set():
                            return
                        if time.monotonic() > deadline:
                            logger.error(
                                "miso_generation_timeout", request_id=request_id,
                                endpoint="stream", limit_s=round(limit_s, 1),
                            )
                            _offer(StreamAborted(f"generation exceeded its {limit_s:.1f}s deadline"))
                            return
                        if not _offer(chunk.astype("<f4", copy=False).tobytes()):
                            return
                _offer(SENTINEL)
            except Exception as exc:  # surfaced to the consumer, then logged
                _offer(exc)
            finally:
                producer_done.set()

        _mgr.run_locked(_producer)  # no await since acquire_gen: the lock can't leak

        async def _next_item():
            """The next queued item. When the producer gave up on a stalled client it
            queues nothing more, so the stream ends as soon as the queue is drained,
            not after MISO_STREAM_CHUNK_TIMEOUT_S. Otherwise that timeout still applies."""
            end = time.monotonic() + STREAM_CHUNK_TIMEOUT_S
            while True:
                try:
                    return await asyncio.wait_for(queue.get(), 0.25)
                except asyncio.TimeoutError:
                    if producer_done.is_set() and queue.empty():
                        logger.error(
                            "miso_generation_timeout", request_id=request_id, endpoint="stream",
                            reason="producer_gone",
                        )
                        raise StreamAborted("the generator stopped before the utterance was complete") from None
                    if time.monotonic() >= end:
                        logger.error(
                            "miso_generation_timeout", request_id=request_id, endpoint="stream",
                            reason="no_chunk", waited_s=STREAM_CHUNK_TIMEOUT_S,
                        )
                        raise StreamAborted(f"no chunk within {STREAM_CHUNK_TIMEOUT_S}s") from None

    async def body_iter():
        try:
            while True:
                item = await _next_item()
                if item is SENTINEL:
                    break
                if isinstance(item, Exception):
                    if not isinstance(item, StreamAborted):
                        logger.error("miso_stream_failed", request_id=request_id, error=str(item), exc_info=item)
                    # Raising after the headers aborts the response: the client sees an
                    # incomplete chunked body, not a clean end of truncated audio.
                    raise StreamAborted(str(item)) from item
                yield item
        finally:
            # No awaits here: under a disconnect they would be cancelled again.
            stop.set()

    return _PCMStreamResponse(
        body_iter(),
        stop,
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(SAMPLE_RATE),
            "X-Audio-Format": "pcm_f32le",
            "X-Channels": "1",
            "X-Echo-Watermark": "none",  # the mark needs the whole clip; only /synthesise has it
            "Cache-Control": "no-store",
            "X-Echo-Engine": "miso",
            "X-Echo-Model": quote(MODEL_SOURCE),
            "X-Echo-Clone": quote(req.voice_clone_id or ""),
            "X-Echo-Renderer": "local",
        },
    )


# ── POST /analyze-clips ───────────────────────────────────────────────────────
# Miso is one-shot, so unlike XTTS we cannot score embedding *consistency*
# (no get_conditioning_latents). We return the same response schema the UI reads
# (clips[].score/rank/recommended, order, threshold) using quality-only metrics:
# clipping, usable speech seconds, and VAD-derived SNR. `consistency` is null.


def _quick_clip_metrics(path: str) -> dict:
    import torch
    import torchaudio
    import torchaudio.functional as AF

    m: dict = {"flags": []}
    wav, sr = torchaudio.load(path)
    mag = wav.abs()
    m["raw_seconds"] = round(wav.shape[-1] / sr, 2)
    m["peak"] = round(float(mag.max().item()) if mag.numel() else 0.0, 3)
    m["clip_ratio"] = round(float((mag > 0.99).float().mean().item()) if mag.numel() else 0.0, 4)

    mono = wav.mean(dim=0, keepdim=True) if wav.shape[0] > 1 else wav
    s16 = mono.squeeze(0) if sr == 16000 else AF.resample(mono, sr, 16000).squeeze(0)
    m["speech_seconds"] = m["raw_seconds"]
    m["snr_db"] = None
    m["noise_floor_dbfs"] = None
    try:
        from silero_vad import get_speech_timestamps

        ts = get_speech_timestamps(s16, _get_vad_model(), sampling_rate=16000, return_seconds=True)
        if not ts:
            m["flags"].append("vad_no_speech")
            m["speech_seconds"] = 0.0  # measured, unlike the None of vad_failed below
            return m
        total = s16.shape[-1]
        inset = int(0.05 * 16000)
        speech_segs, noise_segs = [], []
        prev_end = 0
        for t in ts:
            a, b = max(0, int(t["start"] * 16000)), min(total, int(t["end"] * 16000))
            if b > a:
                speech_segs.append(s16[a:b])
            g0, g1 = prev_end + inset, int(t["start"] * 16000) - inset
            if g1 - g0 > inset:
                noise_segs.append(s16[g0:g1])
            prev_end = int(t["end"] * 16000)
        tail = prev_end + inset
        if total - tail > inset:
            noise_segs.append(s16[tail:total])
        if speech_segs:
            speech = torch.cat(speech_segs)
            m["speech_seconds"] = round(speech.shape[-1] / 16000, 2)
            if noise_segs:
                noise = torch.cat(noise_segs)
                if noise.numel() > int(0.2 * 16000):
                    nrms = float(torch.sqrt(torch.mean(noise ** 2)).item())
                    srms = float(torch.sqrt(torch.mean(speech ** 2)).item())
                    m["noise_floor_dbfs"] = round(20.0 * math.log10(nrms + 1e-9), 1)
                    if srms > 0:
                        m["snr_db"] = round(20.0 * math.log10((srms + 1e-9) / (nrms + 1e-9)), 1)
    except Exception as exc:
        m["speech_seconds"] = None  # unmeasured: the clip's length says nothing about how much of it is speech
        m["flags"].append(f"vad_failed:{exc}")
    return m


def _analyze_clips(raw_paths: list[str], names: list[str]) -> dict:
    if len(raw_paths) != len(names):
        # zip() would drop the extra clips silently and the scores would no longer line up with the caller's clips.
        raise ValueError(f"{len(raw_paths)} clips but {len(names)} names")
    items: list[dict] = []
    for path, name in zip(raw_paths, names, strict=True):
        item: dict = {"name": name, "flags": [], "consistency": None}
        try:
            item.update(_quick_clip_metrics(path))
        except Exception as exc:
            item["flags"].append(f"unreadable:{exc}")
            item["score"] = 0
            item["recommended"] = False
            items.append(item)
            continue

        snr = item.get("snr_db")
        q_snr = clamp01((snr - 10.0) / 25.0) if snr is not None else 0.7
        raw_speech = item.get("speech_seconds")  # None: unmeasured; 0.0: measured, no speech
        speech = raw_speech or 0.0
        q_dur = clamp01(speech / 6.0)
        q_clip = 1.0 - clamp01((item.get("clip_ratio") or 0.0) / 0.02)
        quality = 0.4 * q_snr + 0.35 * q_dur + 0.25 * q_clip
        item["score"] = round(quality * 100)
        item["_anchor"] = quality + 0.25 * clamp01(speech / REF_MAX_SECONDS)

        if (item.get("clip_ratio") or 0.0) > 0.01:
            item["flags"].append("clipping")
        if snr is not None and snr < 15:
            item["flags"].append("noisy")
        if raw_speech is not None and speech < 2.0:
            item["flags"].append("very_short")
        item["recommended"] = item["score"] >= ANALYZE_SCORE_THRESHOLD and raw_speech != 0
        item["flags"] = sorted(set(item["flags"]))
        items.append(item)

    order = sorted(range(len(items)), key=lambda i: items[i].get("_anchor", 0.0), reverse=True)
    for rank, idx in enumerate(order):
        items[idx]["rank"] = rank
    for item in items:
        item.pop("_anchor", None)

    return {
        "clips": items,
        "order": order,
        "threshold": ANALYZE_SCORE_THRESHOLD,
        "gpt_cond_len": REF_MAX_SECONDS,  # XTTS parity key; Miso ref cap (s)
        "engine": "miso",
    }


def _upload_refused(exc: ValueError) -> JSONResponse:
    """An upload over its cap is 413; a malformed one is 400."""
    return JSONResponse(status_code=413 if isinstance(exc, TooLarge) else 400, content={"error": str(exc)})


@app.post("/analyze-clips")
async def analyze_clips(request: Request):
    """Score candidate clips and recommend a subset + ordering (no clone made).

    Reads the ``audio`` multipart parts directly (robust to the lone-file-list
    body-parsing quirk in some Starlette versions)."""
    too_many = JSONResponse(status_code=422, content={"error": f"At most {MAX_CLIPS} clips (MISO_MAX_CLIPS)"})
    try:
        # _UploadBodyCap bounds the bytes; these bound how many parts get spooled within them.
        # nosemgrep: unbounded-read -- _UploadBodyCap (added to the app above) refuses a body over MISO_MAX_CLIPS clips
        form = await request.form(max_files=MAX_CLIPS, max_fields=_MAX_FORM_FIELDS)
    except StarletteHTTPException as exc:
        if "Too many files" in str(exc.detail):
            return too_many
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})
    clips = [u for u in form.getlist("audio") if hasattr(u, "read")]
    if not clips:
        return JSONResponse(status_code=422, content={"error": "No clips provided"})
    if len(clips) > MAX_CLIPS:
        return too_many

    raw_paths: list[str] = []
    names: list[str] = []
    try:
        for clip in clips:
            try:
                data = await read_upload(clip, MAX_CLIP_BYTES, what="audio clip")
            except (TooLarge, BadInput) as exc:
                return _upload_refused(exc)
            suffix = os.path.splitext(clip.filename or "")[1] or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                # Record the path before writing: a write that fails (ENOSPC, say) must still be unlinked.
                # Listed before the write: the finally above only unlinks what is in raw_paths, and a write that
                # fails (ENOSPC on temp storage) must not leave the file behind. Same order as _save_clips in
                # engines/xtts/xtts_server.py (_save_clips) and /clone-voice below.
                raw_paths.append(f.name)
                f.write(data)
            names.append(clip.filename or f"clip-{len(names) + 1}")
        result = await asyncio.to_thread(_analyze_clips, raw_paths, names)
    finally:
        for path in raw_paths:
            try:
                os.unlink(path)
            except OSError:
                pass
    return result


# ── POST /clone-voice ─────────────────────────────────────────────────────────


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



@app.post("/clone-voice", dependencies=[Depends(_clone_consumer)])
async def clone_voice(
    audio: list[UploadFile] = File(...),
    reference_text: str = Form(""),
    companion_id: str = Form(...),
    voice_name: str = Form(""),
    language: str = Form("en"),
    consent_id: str = Form(""),
    consumer: str | None = Depends(_clone_consumer),
):
    """Create a one-shot Miso clone from one or more reference clips.

    Clips are standardised (mono → 24 kHz → high-pass → VAD trim → loudness),
    concatenated (capped at MISO_REF_MAX_SECONDS) and stored with their
    transcript + speaker as `voice_clones/{companion_id}/prompt.safetensors`, plus a
    `meta.json` sidecar — the same layout the XTTS sidecar uses, so /clones,
    download and import are unchanged. `reference_text` is the transcript of the
    reference audio; if empty and MISO_STT_URL is set, each stored clip is
    transcribed there (in `language`) and meta.json records
    `reference_text_source: "stt"`. A `reference_text` that no longer matches the
    stored audio (a clip failed preprocessing, or the cap cut the reference) is
    replaced the same way, or refused with 422 when MISO_STT_URL is unset.
    """
    consent_id, consent_error = _consent_from_form(consent_id)
    if consent_error:
        return JSONResponse(status_code=422, content={"error": consent_error})

    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Model still loading"})

    companion_id = (companion_id or "").strip()
    if not _is_valid_companion_id(companion_id):
        return JSONResponse(
            status_code=422,
            content={"error": "companion_id must match ^[A-Za-z0-9_-]{1,64}$"},
        )
    clips = audio if isinstance(audio, list) else [audio]
    if not clips:
        return JSONResponse(status_code=422, content={"error": "At least one reference clip is required"})
    if len(clips) > MAX_CLIPS:
        return JSONResponse(status_code=422, content={"error": f"At most {MAX_CLIPS} clips (MISO_MAX_CLIPS)"})

    import torch

    raw_paths: list[str] = []
    reports: list[dict] = []
    try:
        segments = []
        for clip in clips:
            try:
                clip_bytes = await read_upload(clip, MAX_CLIP_BYTES, what="audio clip")
            except (TooLarge, BadInput) as exc:
                return _upload_refused(exc)
            suffix = os.path.splitext(clip.filename or "")[1] or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(clip_bytes)
                raw_paths.append(f.name)

        def _owned_now() -> bool:
            with _clone_write_lock(companion_id):
                return _owned_by_another(companion_id, consumer)

        # Early, once the upload is known to be in bounds: another consumer's id costs no preprocessing or STT.
        # _store checks again under the lock before writing.
        if await asyncio.to_thread(_owned_now):
            return JSONResponse(status_code=404, content={"error": f"Voice clone not found: {companion_id}"})

        for clip, raw_path in zip(clips, raw_paths):
            try:
                samples, report = await asyncio.to_thread(_preprocess_reference, raw_path)
                report["name"] = clip.filename
                segments.append(samples)
                reports.append(report)
            except Exception as exc:
                logger.warning("clip_preprocess_failed", name=clip.filename, error=str(exc))
                reports.append({"name": clip.filename, "warnings": [f"preprocess_failed:{exc}"], "applied": []})

        if not segments:
            return JSONResponse(status_code=422, content={"error": "No usable reference audio after preprocessing"})

        ref_audio = torch.cat(segments)
        max_samps = int(REF_MAX_SECONDS * SAMPLE_RATE)
        lengths = [seg.shape[-1] for seg in segments]
        # A clip that starts past the cap is not in the clone at all.
        num_clips = sum(1 for start in itertools.accumulate([0] + lengths[:-1]) if start < max_samps)
        capped = ref_audio.shape[-1] > max_samps
        if capped:
            ref_audio = ref_audio[:max_samps]
        total_seconds = round(ref_audio.shape[-1] / SAMPLE_RATE, 2)
        if total_seconds < 2.0:
            return JSONResponse(
                status_code=422,
                content={"error": "Usable speech under 2 seconds after preprocessing (6+ recommended)"},
            )
    finally:
        for path in raw_paths:
            try:
                os.unlink(path)
            except OSError:
                pass

    ref_text = (reference_text or "").strip()
    ref_text_discarded = None
    if ref_text and (len(segments) < len(clips) or capped):
        # Miso conditions on the (audio, text) pair, and the caller's transcript
        # covers audio the clone no longer holds.
        ref_text_discarded = (
            f"{len(clips) - len(segments)} clip(s) failed preprocessing"
            if len(segments) < len(clips)
            else f"the reference was cut to MISO_REF_MAX_SECONDS ({REF_MAX_SECONDS:g} s)"
        )
        if not STT_URL:
            return JSONResponse(
                status_code=422,
                content={
                    "error": f"reference_text no longer matches the stored audio: {ref_text_discarded}. "
                    "Send only the clips it transcribes, within the cap, or leave reference_text empty.",
                    "clips": reports,
                },
            )
        logger.warning("clone_reference_text_discarded", companion_id=companion_id, reason=ref_text_discarded)
        ref_text = ""
    ref_text_source = "request" if ref_text else None
    stt_info = None
    if not ref_text and STT_URL:
        # Named in the log so each upload of reference audio says which setting opted in. The URL is not logged.
        logger.info("clone_reference_to_stt", companion_id=companion_id, source=STT_SOURCE)
        # Transcribe what is stored (the clips that survived preprocessing, trimmed
        # and capped), not an upload: Miso conditions on the (audio, text) pair.
        pieces = _stored_clip_pieces(ref_audio, lengths, SAMPLE_RATE // 2)
        try:
            ref_text, stt_info = await asyncio.to_thread(_transcribe_clips, pieces, _primary_language(language))
        except STTError as exc:
            logger.warning("clone_transcribe_failed", companion_id=companion_id, status=exc.status, error=str(exc))
            return exc.response()
        ref_text_source = "stt"
    elif not ref_text and STT_SUITE_WHISPER_IGNORED:
        logger.warning(
            "clone_stt_suite_fallback_ignored",
            companion_id=companion_id,
            reason="MISO_STT_URL is unset; ARGUS_WHISPER_URL is not an opt-in for reference clips",
        )

    speaker = DEFAULT_SPEAKER
    prompt = {
        "ref_audio": ref_audio.detach().cpu().to(torch.float32),
        "ref_text": ref_text,
        "speaker": speaker,
        "sample_rate": SAMPLE_RATE,
        "engine": "miso",
    }
    prompt_bytes = _prompt_to_safetensors(prompt)
    s3_key = f"voice_clones/{companion_id}/prompt.pt"
    meta = {
        "voice_clone_id": s3_key,
        "companion_id": companion_id,
        "name": voice_name or companion_id,
        # The clips used: one that failed preprocessing or that the cap cut out is not in the clone.
        "num_clips": num_clips,
        "total_seconds": total_seconds,
        "has_transcript": bool(ref_text),
        # "request" (the caller's reference_text), "stt" (machine-made via MISO_STT_URL) or null.
        "reference_text_source": ref_text_source,
        **({"reference_text_stt": stt_info} if stt_info else {}),
        # Why the caller's reference_text was replaced by STT's.
        **({"reference_text_discarded": ref_text_discarded} if ref_text_discarded else {}),
        "engine": "miso",
        "owner": consumer,
        "consent_id": consent_id,
        "created_at": time.time(),
    }

    def _store() -> bool:
        with _clone_write_lock(companion_id):
            if _owned_by_another(companion_id, consumer):
                return False  # another consumer's clone: never overwritten, never taken over
            # Re-cloning overwrites meta.json; keep any pinned temperature/top-k.
            meta.update(_sampling_meta_fields(_load_clone_meta(s3_key)))
            _store_clone_objects(companion_id, s3_key, prompt_bytes, meta, prompt)
            return True

    if not await asyncio.to_thread(_store):
        return JSONResponse(status_code=404, content={"error": f"Voice clone not found: {companion_id}"})

    logger.info("voice_cloned", companion_id=companion_id, clips=num_clips, uploaded=len(clips), duration=total_seconds, s3_key=s3_key)
    return {**meta, "duration": total_seconds, "clips": reports}


# ── GET /clones, download, import ─────────────────────────────────────────────


# What a clone was made to say, and who made it: never part of the unauthenticated listing. `owner` names the
# consumer whose token owns the clone, and GET /clones takes no token.
_UNLISTED_META_FIELDS = frozenset({"ref_text", "reference_text", "owner"})


def _list_clones() -> list[dict]:
    clones: list[dict] = []
    for key in _storage.list_keys("voice_clones/"):
        if not key.endswith("/meta.json"):
            continue
        try:
            meta = json.loads(_storage.get(key).decode("utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
            # The listing takes no token. This server keeps a clone's transcript in its prompt and its consumer in
            # its owner record, both of which only its owner reads, but a meta.json may carry either.
            clones.append({k: v for k, v in meta.items() if k not in _UNLISTED_META_FIELDS})
        except Exception as exc:
            logger.warning("clone_meta_unreadable", key=key, error=str(exc))

    def _created(c: dict) -> float:
        value = c.get("created_at")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

    clones.sort(key=_created, reverse=True)
    return clones


@app.get("/clones")
async def list_clones():
    try:
        clones = await asyncio.to_thread(_list_clones)
    except Exception as exc:
        logger.error("clone_list_error", error=str(exc))
        return JSONResponse(status_code=500, content={"error": f"Failed to list clones: {exc}"})
    return {"clones": clones}


def _resolve_clone_companion_id(companion_id: str) -> Optional[str]:
    """Map a delete id to one stored companion_id, or None when that is not safe.

    Exact id or name (case-insensitive) is collected across every clone before
    any slug is considered. A slug match is used only when nothing matched
    exactly and exactly one clone slugs to the input. Two matches in either
    tier return None, so a delete cannot land on an arbitrary clone. None
    deletes nothing: the route answers 404.
    """
    raw = (companion_id or "").strip()
    if not raw:
        return None

    def _stored(cid: str) -> bool:
        return _is_valid_companion_id(cid) and _clone_stored(f"voice_clones/{cid}/prompt.pt")

    if raw.startswith("voice_clones/"):
        # Accept only `voice_clones/{id}` or `voice_clones/{id}/prompt.pt` for an
        # existing clone; never '', '.', '..' or nested paths.
        parts = raw.split("/")
        if len(parts) == 2 or (len(parts) == 3 and parts[2] == "prompt.pt"):
            if _stored(parts[1]):
                return parts[1]
        return None

    # Strict slug (no `voice-<ts>` fallback): an input with no slug characters,
    # like '..', must not match every clone whose name also slugifies to ''.
    def _strict_slug(value: str) -> str:
        return _SLUG_RE.sub("-", (value or "").strip().lower()).strip("-")

    def _add(bucket: list[str], cid: str) -> None:
        if cid not in bucket:
            bucket.append(cid)

    slug = _strict_slug(raw)
    needle = raw.lower()
    exact: list[str] = []
    fuzzy: list[str] = []

    # A stored key equal to the raw id is an exact id match. It does not win
    # on its own: another clone with the same name is a second exact match.
    if _stored(raw):
        _add(exact, raw)

    for clone in _list_clones():
        cid = str(clone.get("companion_id", ""))
        name = str(clone.get("name", ""))
        if not _is_valid_companion_id(cid):
            continue
        if raw == cid or raw == name or needle == cid.lower() or needle == name.lower():
            _add(exact, cid)
            continue
        if slug and (slug == cid or slug == _strict_slug(name)):
            _add(fuzzy, cid)

    if len(exact) > 1:
        return None
    if len(exact) == 1:
        return exact[0]

    # Slug fallback, including a stored id whose meta.json was unreadable.
    # Counted only when it is the sole slug match.
    if slug and slug != raw and _stored(slug):
        _add(fuzzy, slug)
    if len(fuzzy) == 1:
        return fuzzy[0]
    return None


def _delete_clone(companion_id: str, consumer: str | None = None) -> bool:
    """Delete a clone by id or name. False when there is none, the id is ambiguous, or it is another consumer's."""
    cid = _resolve_clone_companion_id(companion_id)
    if not cid or not _is_valid_companion_id(cid):
        return False
    with _clone_write_lock(cid):
        if _owned_by_another(cid, consumer):
            return False
        return _delete_clone_objects(cid)


def _delete_clone_objects(cid: str) -> bool:
    """Delete every object of a clone. Hold ``_clone_write_lock(cid)``.

    The prompt goes first and ``meta.json`` last, and ``meta.json`` stays if anything else could not be deleted:
    it holds the owner, and a prompt left behind without it would be an unowned clone, open to every caller. A
    delete that fails raises (the route answers 500), so a clone that is still partly stored is never reported as
    deleted; the next delete finishes it. The cache entry goes either way."""
    prefix = f"voice_clones/{cid}/"
    keys = [k for k in _storage.list_keys(prefix) if k.startswith(prefix)]
    if not keys:
        return False

    prompt_key, meta_key = _clone_prompt_key(cid), f"{prefix}meta.json"
    keys.sort(key=lambda k: (k == meta_key, k not in (_prompt_object(prompt_key), prompt_key), k))
    removed = 0
    failed: list[str] = []
    try:
        for key in keys:
            if key == meta_key and failed:
                failed.append(f"{key}: kept, it records the owner")
                break
            try:
                if _storage.delete(key):
                    removed += 1
            except Exception as exc:
                failed.append(f"{key}: {exc}")
    finally:
        with _clone_cache_lock:
            for key in keys:
                _clone_cache.pop(key, None)
            _clone_cache.pop(prompt_key, None)
    if failed:
        logger.error("clone_delete_partial", companion_id=cid, deleted=removed, failed=failed)
        raise RuntimeError(f"{len(failed)} of {len(keys)} objects were not deleted ({'; '.join(failed[:5])})")
    logger.info("voice_deleted", companion_id=cid, keys=keys)
    return removed > 0


@app.delete("/clones/{companion_id}", dependencies=[Depends(_clone_consumer)])
async def delete_clone(companion_id: str, consumer: str | None = Depends(_clone_consumer)):
    """Delete a stored clone. A missing, ambiguous, or another consumer's id is a 404."""
    try:
        removed = await asyncio.to_thread(_delete_clone, companion_id, consumer)
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_delete_error", request_id=request_id, companion_id=companion_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to delete clone", "request_id": request_id})
    if not removed:
        return JSONResponse(status_code=404, content={"error": f"Voice clone not found: {companion_id}"})
    return {"status": "deleted", "companion_id": companion_id}


# Clone archive format (download and import). The prompt travels as
# prompt.safetensors: every tensor of the stored prompt (ref_audio) as a tensor,
# and its scalar fields (speaker, sample_rate, ref_text, engine) as strings in the
# safetensors `__metadata__` header. A safetensors file is a JSON header plus raw
# tensor bytes, so parsing one never runs code. A legacy prompt.pt (a torch pickle)
# in an uploaded archive is refused: torch.load(weights_only=True) on untrusted
# bytes is CVE-2025-32434 on torch 2.4, and later torch releases keep finding
# unpickler bypasses.
#
# A stored clone is the same prompt.safetensors, beside its meta.json, so this server has no unpickler to reach
# (ADR 0012). voice_clones/<id>/prompt.pt is still the clone's public voice_clone_id, but an object at that key is a
# pickle an older version wrote: never read here, only converted by migrate_clones.py.
_ARCHIVE_PROMPT = "prompt.safetensors"
_LEGACY_ARCHIVE_PROMPT = "prompt.pt"
_ARCHIVE_FORMAT = "miso-clone"
_ARCHIVE_FORMAT_VERSION = "1"
_ARCHIVE_INT_RE = re.compile(r"-?[0-9]{1,9}")


def _prompt_to_safetensors(prompt: dict) -> bytes:
    """Serialise a validated clone prompt as prompt.safetensors, stored and archived alike."""
    import torch
    from safetensors.torch import save

    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in prompt.items() if torch.is_tensor(v)}
    metadata = {
        "format": _ARCHIVE_FORMAT,
        "format_version": _ARCHIVE_FORMAT_VERSION,
        "engine": "miso",
        "speaker": str(_prompt_int(prompt.get("speaker", DEFAULT_SPEAKER), "speaker")),
        "sample_rate": str(_prompt_int(prompt.get("sample_rate", SAMPLE_RATE), "sample_rate")),
        "ref_text": str(prompt.get("ref_text", "") or ""),
    }
    return save(tensors, metadata=metadata)


def _safetensors_metadata(data: bytes) -> dict:
    """Read the `__metadata__` string map from a safetensors header (no tensors)."""
    if len(data) < 8:
        raise ValueError("prompt.safetensors is truncated")
    header_len = int.from_bytes(data[:8], "little")
    if header_len > len(data) - 8:
        raise ValueError("prompt.safetensors has a malformed header")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"prompt.safetensors has a malformed header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("prompt.safetensors has a malformed header")
    metadata = header.get("__metadata__") or {}
    if not (isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values())):
        raise ValueError("prompt.safetensors metadata must map names to strings")
    return metadata


def _prompt_int(value, field: str) -> int:
    """An integral scalar from a clone prompt. A float such as 3.7 is refused, not truncated."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"prompt {field} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    item = getattr(value, "item", None)
    if callable(item):
        return _prompt_int(item(), field)
    raise ValueError(f"prompt {field} must be an integer")


def _archive_int(metadata: dict, field: str, default: int) -> int:
    value = metadata.get(field)
    if value is None:
        return default
    if not _ARCHIVE_INT_RE.fullmatch(value.strip()):
        raise ValueError(f"prompt.safetensors has a malformed {field}: {value[:32]!r}")
    return int(value)


def _prompt_from_safetensors(data: bytes, fallback_ref_text="") -> dict:
    """Parse and validate a prompt.safetensors, uploaded or stored, into a clone prompt.

    Only safetensors' own parser touches the bytes: no pickle, no torch.load."""
    import torch
    from safetensors.torch import load

    metadata = _safetensors_metadata(data)
    engine = metadata.get("engine")
    if engine is not None and engine.strip().lower() != "miso":
        raise ValueError(f"prompt.safetensors is a {engine[:32]!r} clone, not a Miso one")
    try:
        tensors = load(data)
    except Exception as exc:
        raise ValueError(f"Invalid prompt.safetensors: {exc}") from exc
    ref_audio = tensors.get("ref_audio")
    if ref_audio is None:
        raise ValueError("prompt.safetensors must contain a Miso clone (ref_audio)")
    if ref_audio.ndim < 1 or ref_audio.numel() == 0:
        raise ValueError("ref_audio is empty")
    # Integer and bool samples have no agreed scale (int16 full-scale is not 1.0).
    # Refuse them, and complex, instead of casting and guessing the waveform.
    if not ref_audio.is_floating_point():
        raise ValueError(f"ref_audio must be floating-point (got {ref_audio.dtype})")
    # Checked as stored: a float64 sample past float32's range becomes infinite in the cast.
    ref_audio = ref_audio.detach().cpu().to(torch.float32)
    if not torch.isfinite(ref_audio).all():
        raise ValueError("ref_audio contains NaN or infinite samples")
    speaker = _archive_int(metadata, "speaker", DEFAULT_SPEAKER)
    sample_rate = _archive_int(metadata, "sample_rate", SAMPLE_RATE)
    if sample_rate <= 0:
        raise ValueError("prompt.safetensors has a malformed sample_rate")
    ref_text = metadata.get("ref_text")
    if ref_text is None:
        ref_text = fallback_ref_text if isinstance(fallback_ref_text, str) else ""
    return {
        "ref_audio": ref_audio,
        "ref_text": ref_text,
        "speaker": speaker,
        "sample_rate": sample_rate,
        "engine": "miso",
    }


def _build_clone_zip(companion_id: str) -> bytes:
    """Bundle a stored clone as prompt.safetensors (+ meta.json).

    The stored prompt is read and validated through _load_clone."""
    if not _is_valid_companion_id(companion_id):
        raise ValueError(f"Invalid voice clone id: {companion_id!r}")
    prompt_key = f"voice_clones/{companion_id}/prompt.pt"
    meta_key = f"voice_clones/{companion_id}/meta.json"
    if not _clone_stored(prompt_key):
        raise FileNotFoundError(f"Voice clone not found: {companion_id}")
    prompt_bytes = _prompt_to_safetensors(_load_clone(companion_id))
    meta_bytes = _storage.get(meta_key) if _storage.exists(meta_key) else None

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(_ARCHIVE_PROMPT, prompt_bytes)
        if meta_bytes is not None:
            zf.writestr("meta.json", meta_bytes)
    return zip_buf.getvalue()


@app.get("/clones/{companion_id}/download", dependencies=[Depends(_clone_consumer)])
async def download_clone(companion_id: str, consumer: str | None = Depends(_clone_consumer)):
    """Download a clone as a zip. Another consumer's clone is a 404."""

    def _download() -> bytes:
        if not _is_valid_companion_id(companion_id):
            raise ValueError(f"Invalid voice clone id: {companion_id!r}")
        with _clone_write_lock(companion_id):
            if _owned_by_another(companion_id, consumer):
                raise FileNotFoundError(f"Voice clone not found: {companion_id}")
            return _build_clone_zip(companion_id)

    try:
        data = await asyncio.to_thread(_download)
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_download_error", request_id=request_id, companion_id=companion_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to bundle clone", "request_id": request_id})
    return Response(
        content=data, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{companion_id}.zip"'},
    )


_MAX_PROMPT_BYTES = 64 * 1024 * 1024
_MAX_META_BYTES = 1024 * 1024


class CloneExistsError(Exception):
    """The import's target companion_id already has a clone (and replace was not set)."""


class CloneOwnedByOtherError(Exception):
    """The import's target companion_id is another consumer's clone. Answered as a missing clone is (404)."""


def _import_clone(
    zip_bytes: bytes, companion_override: str, name_override: str, replace: bool = False, owner: str | None = None
) -> dict:
    """Validate and store a clone archive (prompt.safetensors [+ meta.json]).

    The target id comes from the override, else the archive's own metadata, so
    an existing clone under it is never replaced unless ``replace`` is true
    (``CloneExistsError`` otherwise), as on the XTTS engine, and never when
    another consumer owns it (``CloneOwnedByOtherError``, whatever ``replace`` says). An archive holding
    only a legacy prompt.pt is refused unread: uploaded bytes never reach
    torch.load or any other unpickler."""
    try:
        z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as exc:  # not a zip, or one this build can't read (a newer zip version): the archive's fault
        raise ValueError(f"Not a valid zip archive: {exc}") from exc

    names = z.namelist()

    def _member(basename: str):
        return next((n for n in names if n.rsplit("/", 1)[-1] == basename), None)

    prompt_name = _member(_ARCHIVE_PROMPT)
    meta_name = _member("meta.json")
    # The declared size is only a claim: _read bounds what is actually inflated.
    if prompt_name and z.getinfo(prompt_name).file_size > _MAX_PROMPT_BYTES:
        raise ValueError(f"{_ARCHIVE_PROMPT} is unexpectedly large")
    if meta_name and z.getinfo(meta_name).file_size > _MAX_META_BYTES:
        raise ValueError("meta.json is unexpectedly large")
    if not prompt_name:
        if _member(_LEGACY_ARCHIVE_PROMPT):
            raise ValueError(
                "This archive holds a legacy prompt.pt (a pickle), which is no longer imported because "
                "unpickling an uploaded file can run code. Re-export the clone from a Miso engine running "
                "this version: its download now produces prompt.safetensors."
            )
        raise ValueError(f"Archive does not contain {_ARCHIVE_PROMPT}")

    def _read(name: str, limit: int) -> bytes:
        # zipfile reads a deflated member only as far as it is asked to (limit + 1 here; z.read() asks for all of
        # it), but it can't bound reading a bzip2, LZMA or zstd one, so the cap would not hold for those. Miso's own
        # archives are deflated.
        if z.getinfo(name).compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError(
                f"Cannot read {name} from the archive: it is compressed with a method this engine doesn't import "
                "(only stored and deflated members are read)"
            )
        # The archive is in memory, so whatever else zipfile or the decompressor raises is the archive's fault: a bad
        # CRC, an encrypted member, a corrupt or truncated stream.
        try:
            with z.open(name) as f:
                return f.read(limit + 1)
        except Exception as exc:
            raise ValueError(f"Cannot read {name} from the archive: {exc}") from exc

    src_meta: dict = {}
    if meta_name:
        meta_bytes = _read(meta_name, _MAX_META_BYTES)
        try:
            src_meta = json.loads(meta_bytes.decode("utf-8"))
        except (ValueError, RecursionError):  # RecursionError: JSON nested past the parser's limit
            src_meta = {}
        if not isinstance(src_meta, dict):
            src_meta = {}  # valid JSON, but not an object: as good as no sidecar
    engine = src_meta.get("engine")
    if isinstance(engine, str) and engine.strip().lower() not in ("", "miso"):
        raise ValueError(f"Archive is a {engine!r} clone; this engine only imports Miso clones")

    prompt = _prompt_from_safetensors(_read(prompt_name, _MAX_PROMPT_BYTES), src_meta.get("ref_text", ""))
    sample_rate = prompt["sample_rate"]

    def _meta_str(field: str) -> str:
        # A lone surrogate (valid JSON, "\ud800") can't be encoded, so it would break every response naming the clone.
        value = src_meta.get(field)
        return value.encode("utf-8", "ignore").decode("utf-8").strip() if isinstance(value, str) else ""

    num_clips = src_meta.get("num_clips")
    if isinstance(num_clips, bool) or not isinstance(num_clips, (int, float)) or not 0 <= num_clips <= 1000:
        num_clips = 0

    companion_id = (companion_override or "").strip() or _meta_str("companion_id")
    companion_id = _slugify(companion_id or name_override or _meta_str("name") or "imported-voice")
    companion_id = companion_id[:64].strip("-") or f"voice-{int(time.time())}"
    if not _is_valid_companion_id(companion_id):
        raise ValueError(f"Invalid companion_id: {companion_id!r}")
    # Re-serialised from the validated tensors, so the stored prompt holds only what validation passed.
    prompt_bytes = _prompt_to_safetensors(prompt)
    s3_key = f"voice_clones/{companion_id}/prompt.pt"
    # The archive's own consent record comes back with the clone, so restoring a backup keeps it. The voice may be a
    # different one from the clone it replaces, so that clone's consent is never carried over.
    consent_id = src_meta.get("consent_id")
    if not (isinstance(consent_id, str) and _CONSENT_ID_RE.fullmatch(consent_id)):
        if _require_consent():
            raise ValueError(
                "The archive's meta.json names no valid consent_id, which clones/import needs while "
                "ARGUS_ECHO_REQUIRE_CONSENT is set"
            )
        consent_id = None
    meta = {
        "voice_clone_id": s3_key,
        "companion_id": companion_id,
        "name": name_override or _meta_str("name") or companion_id,
        "num_clips": int(num_clips) if num_clips == int(num_clips) else 0,
        # From the validated prompt, never the sidecar; the clone's own rate, which need not be this server's.
        "total_seconds": round(prompt["ref_audio"].shape[-1] / sample_rate, 2),
        "imported": True,
        "engine": "miso",
        "owner": owner,
        "consent_id": consent_id,
        "created_at": time.time(),
        **_sampling_meta_fields(src_meta),
    }
    with _clone_write_lock(companion_id):
        if _owned_by_another(companion_id, owner):
            raise CloneOwnedByOtherError(f"Voice clone not found: {companion_id}")
        if not replace and _clone_stored(s3_key):
            raise CloneExistsError(f"Voice clone {companion_id!r} already exists; send replace=true to overwrite")
        _store_clone_objects(companion_id, s3_key, prompt_bytes, meta, prompt)
    logger.info("voice_imported", companion_id=companion_id, s3_key=s3_key)
    return {**meta, "duration": meta["total_seconds"]}


@app.post("/clones/import", dependencies=[Depends(_clone_consumer)])
async def import_clone(
    archive: UploadFile = File(...),
    voice_name: str = Form(""),
    companion_id: str = Form(""),
    replace: bool = Form(False),
    consumer: str | None = Depends(_clone_consumer),
):
    """Import a downloaded voice archive. 409 when the target id already has a
    clone, unless ``replace`` is true; 404 when another consumer owns it, whatever
    ``replace`` says."""
    try:
        data = await read_upload(archive, MAX_ARCHIVE_BYTES, what="clone archive")
    except (TooLarge, BadInput) as exc:
        return _upload_refused(exc)
    try:
        meta = await asyncio.to_thread(_import_clone, data, companion_id, voice_name, replace, owner=consumer)
    except CloneExistsError as exc:
        return JSONResponse(status_code=409, content={"error": str(exc)})
    except CloneOwnedByOtherError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_import_error", request_id=request_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to import voice", "request_id": request_id})
    return meta


# ── GET /speakers ─────────────────────────────────────────────────────────────


@app.get("/speakers")
async def list_speakers():
    """Miso is clone-first and has no named studio speakers; it uses integer
    speaker ids for multi-speaker dialogue. We advertise a couple so the UI's
    dropdown has sane built-ins; custom voices come from /clones."""
    speakers = [
        {"id": str(i), "name": f"Speaker {i}", "language": "en", "languages": list(SUPPORTED_LANGS)}
        for i in range(NUM_SPEAKERS)
    ]
    return {"speakers": speakers}


# ── GET /health ───────────────────────────────────────────────────────────────



# What shapes the audio besides the weights and the code: two builds of one revision can install different
# libraries (#32), so /health names them. Read once (importlib.metadata, and torch for CUDA and cuDNN).
RUNTIME_PACKAGES = ("moshi", "transformers", "torchaudio", "numpy")


@functools.lru_cache(maxsize=1)
def _runtime() -> dict:
    """``/health``'s ``image.runtime``: ``{name: version or None}`` for python, torch, CUDA, cuDNN and
    RUNTIME_PACKAGES. Blocking the first time (it imports torch): call it in a thread."""
    import importlib.metadata
    import platform

    out: dict = {"python": platform.python_version(), "torch": None, "cuda": None, "cudnn": None}
    torch = None
    with contextlib.suppress(ImportError):  # no torch installed (the engines' tests): torch, cuda, cudnn stay null
        import torch
    if torch is not None:
        version = getattr(torch, "__version__", None)
        out["torch"] = str(version) if version else None
        out["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
        cudnn = None
        with contextlib.suppress(Exception):  # a CPU-only build, or a stand-in torch, has no cuDNN to name
            cudnn = torch.backends.cudnn.version()
        out["cudnn"] = str(cudnn) if cudnn else None
    for name in RUNTIME_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


async def _health_unready() -> Optional[dict]:
    """The body of a ``503`` from ``/health``, or None while the engine serves: ``{"status": "loading"}`` while the
    model loads, and the engine's fields with ``"status": "stuck"`` when the GPU lock has been held past any possible
    generation (that fails the container healthcheck). These are the bodies Miso has always sent, not ServiceHealth."""
    if _mgr.state == ModelState.LOADING:
        return {"status": "loading"}
    busy = _mgr.busy_info()
    if _is_stuck(busy):
        return {
            "status": "stuck",
            "capabilities": ["tts"],
            **_health_fields(busy),
            "image": _image(await asyncio.to_thread(_runtime)),
            "stuck_after_s": STUCK_AFTER_S,
        }
    return None


def _image(runtime: dict) -> dict:
    # The release and revision baked in at build time, and the runtime libraries (_runtime); a container can't see
    # its own image digest.
    return {"version": ECHO_VERSION, "revision": ECHO_REVISION, "runtime": runtime}


def _health_fields(busy: Optional[dict]) -> dict:
    """Miso's own ``/health`` fields, beside ServiceHealth's (``image`` is added by the caller)."""
    return {
        # A bool, as argus-cortex's ResidentHealth and argus-iris expect;
        # who holds the GPU lock is in `active` (smk762/voluptas#26).
        "busy": busy is not None,
        "active": busy,
        "engine": "miso",
        "languages": list(SUPPORTED_LANGS),
        "honoured_fields": list(HONOURED_FIELDS),
        "model": MODEL_SOURCE,
        "device": DEVICE,
        "model_state": _mgr.state.value,
        "sample_rate": SAMPLE_RATE,
        "storage": STORAGE_BACKEND,
        "keep_alive_gpu": KEEP_ALIVE_GPU,
        "keep_alive_cpu": KEEP_ALIVE_CPU,
        "idle_s": round(_mgr._idle_s(), 1) if _mgr.state in (ModelState.GPU, ModelState.CPU) else None,
        "error": _mgr.error,
        "rss_mb": _rss_mb(),
        "gpu": _gpu_memory_info(),
        # Where an empty reference_text would send clip audio. suite_whisper_ignored is the declined fallback.
        "stt_enabled": bool(STT_URL),
        "stt_source": STT_SOURCE,
        "stt_suite_whisper_ignored": STT_SUITE_WHISPER_IGNORED,
    }


async def _health_extra() -> dict:
    return {**_health_fields(_mgr.busy_info()), "image": _image(await asyncio.to_thread(_runtime))}


async def _model_check() -> DependencyCheck:
    """A model that failed to load makes the engine ``degraded`` (still 200: the next request retries the load)."""
    failed = _mgr.state == ModelState.ERROR
    return DependencyCheck(ok=not failed, detail="error" if failed else None)


class _UnreadyHealth:
    """Answers ``GET /health`` with the engine's own ``503`` while it cannot serve (``_health_unready``); every
    other request, and ``/health`` while it serves, goes on to the app. Pure ASGI, so streams are not buffered."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope["method"] == "GET" and scope["path"] == "/health":
            body = await _health_unready()
            if body is not None:
                response = JSONResponse(body, status_code=503, headers={"Cache-Control": "no-store"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


# GET /health is argus-cortex's ServiceHealth (service, version, status, started_at, capabilities, checks, build,
# peer) with ResidentHealth's fields and Miso's own beside it. No readiness=: the 503s stay the ones above, which
# argus-proof and the container healthcheck read. The check only reads state, so it is not cached.
app.add_middleware(_UnreadyHealth)
install_health(
    app,
    service="argus-echo",
    version=ECHO_VERSION,
    build=ECHO_REVISION,
    capabilities=["tts"],  # the echo contracts this engine serves (docs/api.md)
    checks={"model": _model_check},
    extra=_health_extra,
    check_ttl_s=0,
)


# ── GET /media/{key} ──────────────────────────────────────────────────────────
# Serves generated audio (generated/*) for the local storage backend so
# `audio_url` is directly fetchable. Clone artifacts are never served here. (With the S3 backend, URLs point at MinIO
# and this route is unused.)

_MEDIA_PREFIX = "generated"
_MEDIA_CTYPES = {".wav": "audio/wav", ".json": "application/json", ".pt": "application/octet-stream", ".zip": "application/zip"}


@app.get("/media/{key:path}")
async def serve_media(key: str):
    if not isinstance(_storage, LocalStorage):
        return JSONResponse(status_code=404, content={"error": "media route only serves the local backend"})
    # Only generated audio (the audio_url /synthesise returns). voice_clones/* holds a person's reference audio
    # and conditioning, which only the clone routes may hand out (they take a consumer's ARGUS_ECHO_CLONE_TOKENS bearer). Every segment is
    # checked, so "generated/../voice_clones/..." can't step out of the prefix.
    parts = key.split("/")
    if parts[0] != _MEDIA_PREFIX or len(parts) < 2 or any(p in ("", ".", "..") or "\\" in p for p in parts):
        return JSONResponse(status_code=404, content={"error": "not found"})
    try:
        found = _storage.exists(key)
    except ValueError:
        found = False  # a key that would leave the storage root
    if not found:
        return JSONResponse(status_code=404, content={"error": "not found"})
    data = await asyncio.to_thread(_storage.get, key)
    ext = os.path.splitext(key)[1].lower()
    return Response(content=data, media_type=_MEDIA_CTYPES.get(ext, "application/octet-stream"))


# ── Admin ─────────────────────────────────────────────────────────────────────

# /admin/* needs `Authorization: Bearer <ARGUS_ADMIN_TOKEN>` (argus-cortex's admin_bearer). With the token unset the
# routes are closed (503) unless the suite's one dev opt-out applies: ARGUS_ADMIN_INSECURE is exactly 1, the server
# listens on loopback (UVICORN_HOST; unset counts as every interface, which is what the image sets) and
# ARGUS_PUBLISHED_BIND is set and loopback. It never applies in a container. A set token always wins. All of it is
# read per request, so rotating the token needs no restart. The same rule holds on every argus-echo engine.
def _listen_host() -> str:
    return os.environ.get("UVICORN_HOST", "0.0.0.0")


_require_admin = admin_bearer(listen_host=_listen_host)


@app.post("/admin/evict", dependencies=[Depends(_require_admin)])
async def post_admin_evict():
    # The manager swallows a failed demote and records the resulting state.
    return await admin_evict(_mgr)


@app.post("/admin/unload", dependencies=[Depends(_require_admin)])
async def admin_unload():
    await _mgr.unload()
    return {"status": "unloaded", "model_state": _mgr.state.value}


@app.post("/admin/wake", dependencies=[Depends(_require_admin)])
async def post_admin_wake():
    return await admin_wake(_mgr, _load_failed_response)


if __name__ == "__main__":
    import uvicorn

    # Synthesis is unauthenticated, so a server started by hand listens on this machine only until UVICORN_HOST says
    # otherwise (the image sets it to 0.0.0.0), as `uvicorn` starts the other engines. _listen_host still takes unset
    # for every interface: the opt-outs it gates need a loopback bind that was asked for, not assumed.
    uvicorn.run("miso_server:app", host=_bind_host(), port=PORT, log_level="info")

