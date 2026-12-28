"""
argus-echo's speech-to-text engine: faster-whisper (Whisper large-v3-turbo on CTranslate2), FastAPI, port 8031.

Serves the ``stt`` contract (docs/api.md, "Speech to text"):

  POST /transcribe          — multipart WAV/FLAC in, {text, language, duration, segments} out
  POST /transcriptions      — JSON {audio_url | audio_base64, language} in, {text, language, duration_seconds,
                              confidence} out (imported from agent-composer's whisper sidecar)
  WS   /transcribe/stream   — 16 kHz s16le PCM in, partial and final transcripts out, cut by Silero VAD
  GET  /health              — argus-cortex ResidentHealth + engine fields, capabilities ["stt"]
  POST /admin/{evict,unload,wake}

GPU memory lifecycle, as on the TTS engines: unloaded -> gpu on first use; after STT_KEEP_ALIVE_GPU idle
seconds the weights move to host RAM (CTranslate2's unload_model(to_cpu=True)), after a further
STT_KEEP_ALIVE_CPU they are freed. Work holds a lease (ModelManager.lease) for its whole run, and demotion
or unload waits for every lease to drop. A negative keep-alive pins that stage. VRAM is bounded by
CTranslate2's caching allocator (CT2_CUDA_CACHING_ALLOCATOR_CONFIG, set in the Dockerfile) and by
transcribing one request at a time (STT_CONCURRENCY); gpu-tenant.yaml declares the measured peak to iris.

Uploads are read through argus_cortex.limits (read_upload, then open_audio for WAV or FLAC, sniffed from the magic
bytes), so the byte cap, the channel count, the sample rate and the duration are checked before any sample is
decoded. /transcriptions puts its fetched or base64-decoded bytes through the same caps. On both routes, audio that
is not WAV or FLAC (a browser's webm/opus recording, mp3, ...) is decoded by the ffmpeg CLI, reading only from a
pipe (MP4/M4A: a private temp file; see ffmpeg_decode) and only through a demuxer in STT_INPUT_FORMATS, and stopped
at STT_MAX_SECONDS. Nothing is stored: the clip and the transcript stay in memory for the request, and the temp
file is deleted afterwards.

audio_url (/transcriptions) is fetched with argus_cortex.net.afetch: http(s) only, no credentials in the URL, every
address the host resolves to must be global (no loopback, private, link-local/metadata, CGNAT, reserved, multicast
or unspecified, IPv4 embedded in IPv6 included) unless the host is in STT_AUDIO_URL_ALLOWED_HOSTS, the connection is
pinned to the checked address, a redirect is followed only up to STT_AUDIO_URL_MAX_REDIRECTS (default 0) and each
hop is checked again, the body is capped at STT_MAX_UPLOAD_MB as it streams, and the whole fetch at
STT_DOWNLOAD_TIMEOUT. Failures answer one generic 400 or 502.

Env vars:
  STT_MODEL             — Hugging Face repo of the CTranslate2 weights (default mobiuslabsgmbh/faster-whisper-large-v3-turbo)
  STT_MODEL_REVISION    — the repo commit the weights are pinned to (default: the one baked into the image)
  STT_MODEL_PATH        — a local directory of weights; wins over STT_MODEL (the image sets it)
  STT_DEVICE            — "cuda" (default) or "cpu"
  STT_COMPUTE_TYPE      — CTranslate2 compute type (default float16 on cuda, int8 on cpu)
  STT_BEAM_SIZE         — beam width (default 5)
  STT_PRELOAD           — "1" to load at startup
  STT_KEEP_ALIVE_GPU    — idle seconds on the GPU before moving to RAM (default 300)
  STT_KEEP_ALIVE_CPU    — idle seconds in RAM before freeing (default 600)
  STT_CONCURRENCY       — transcriptions run at once (default 1)
  STT_QUEUE_TIMEOUT_S   — how long a request waits for a slot before 503 (default 30)
  STT_MAX_UPLOAD_MB     — upload cap (default 50)
  STT_MAX_SECONDS       — longest audio accepted (default 600)
  STT_STREAM_MAX_SESSIONS, STT_STREAM_MIN_SILENCE_MS, STT_STREAM_MAX_UTTERANCE_S, STT_STREAM_PARTIAL_S,
  STT_VAD_THRESHOLD     — streaming; see docs/api.md
  STT_VAD_FILTER        — "1" (default) runs faster-whisper's Silero VAD pre-filter on /transcriptions (as composer's
                          sidecar did); /transcribe never uses it
  STT_AUDIO_URL_ALLOWED_HOSTS — `host` or `host:port` entries /transcriptions may fetch although they resolve to a
                          private address (e.g. `minio:9000`). Default empty
  STT_AUDIO_URL_MAX_REDIRECTS — redirects an audio_url fetch follows, each re-checked (default 0: none)
  STT_DOWNLOAD_TIMEOUT  — seconds for a whole audio_url fetch (default 30)
  STT_DECODE_TIMEOUT    — seconds for one ffmpeg decode (default 120)
  STT_MAX_DECODES       — requests (/transcribe, /transcriptions) that may decode at once (default 2); the rest
                          wait up to STT_QUEUE_TIMEOUT_S, then 503. Bounds the bytes held and the ffmpeg processes run
  STT_INPUT_FORMATS     — ffmpeg demuxers /transcribe and /transcriptions may decode non-WAV/FLAC audio with (comma
                          list; default plain audio containers, no playlists). "none" accepts WAV/FLAC only
  ECHO_VERSION / ECHO_REVISION — the image's release and git revision (build args), reported in /health as ``image``
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol

import numpy as np
import structlog
from argus_cortex import ModelState
from argus_cortex import settings as suite_settings
from argus_cortex.auth import admin_bearer, admin_insecure_refusal, check_bearer
from argus_cortex.gpu import aregistered, coordinator_from_env
from argus_cortex.limits import (
    DEFAULT_SAMPLE_RATES,
    BadInput,
    TooLarge,
    decode_base64,
    open_audio,
    read_body,
    read_upload,
)
from argus_cortex.net import UrlRefused, afetch, is_loopback_host
from argus_cortex.server import BodyCap
from argus_cortex.service import DependencyCheck, install_health
from declared import API_TOKEN
from fastapi import Depends, FastAPI, File, Form, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import HTTPConnection, Request

logger = structlog.get_logger()

# Values the suite's services share (HF_TOKEN, the S3 credentials, ARGUS_ADMIN_TOKEN) may live in argus-cortex's suite
# file (/etc/argus/suite.env in a container). Copy the ones this process was not given into the environment before
# anything below, or a library, reads it. What the environment already sets wins; no file, nothing happens.
suite_settings.apply()


def _env_float(name: str, default: float) -> float:
    """The setting *name* as a finite float, read as ``suite_settings.get_int`` reads an int: *default* when it is
    unset or blank (``STT_KEEP_ALIVE_GPU=`` in an env file), and *default* with a warning naming the variable (never the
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


# The weights: the CTranslate2 conversion of openai/whisper-large-v3-turbo that faster-whisper's own
# "large-v3-turbo" alias downloads (MIT, like the original), pinned to one commit.
MODEL_REPO = os.getenv("STT_MODEL", "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
MODEL_REVISION = os.getenv("STT_MODEL_REVISION", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf")
# The image's identity, baked in at build time (release.yml); None for a local build.
ECHO_VERSION: str | None = os.getenv("ECHO_VERSION", "").strip() or None
ECHO_REVISION: str | None = os.getenv("ECHO_REVISION", "").strip() or None
MODEL_PATH = os.getenv("STT_MODEL_PATH", "")
DEVICE = os.getenv("STT_DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("STT_COMPUTE_TYPE", "float16" if DEVICE.startswith("cuda") else "int8")
BEAM_SIZE = suite_settings.get_int("STT_BEAM_SIZE", 5)
PRELOAD = os.getenv("STT_PRELOAD", "0") == "1"
KEEP_ALIVE_GPU = _env_float("STT_KEEP_ALIVE_GPU", 300)
KEEP_ALIVE_CPU = _env_float("STT_KEEP_ALIVE_CPU", 600)
CONCURRENCY = max(1, suite_settings.get_int("STT_CONCURRENCY", 1))
QUEUE_TIMEOUT_S = _env_float("STT_QUEUE_TIMEOUT_S", 30)
#: How long a forced unload (shutdown) waits for held leases to drop before giving up without freeing the model.
FORCE_UNLOAD_WAIT_S = 30.0
MAX_DECODES = max(1, suite_settings.get_int("STT_MAX_DECODES", 2))
MAX_UPLOAD_BYTES = int(_env_float("STT_MAX_UPLOAD_MB", 50) * 1024 * 1024)
MAX_SECONDS = _env_float("STT_MAX_SECONDS", 600)
STREAM_MAX_SESSIONS = max(1, suite_settings.get_int("STT_STREAM_MAX_SESSIONS", 4))
STREAM_MIN_SILENCE_MS = suite_settings.get_int("STT_STREAM_MIN_SILENCE_MS", 600)
STREAM_MAX_UTTERANCE_S = _env_float("STT_STREAM_MAX_UTTERANCE_S", 30)
STREAM_PARTIAL_S = _env_float("STT_STREAM_PARTIAL_S", 1.0)
VAD_THRESHOLD = _env_float("STT_VAD_THRESHOLD", 0.5)
# /transcriptions (agent-composer's route). Its byte and duration caps are MAX_UPLOAD_BYTES and MAX_SECONDS.
VAD_FILTER = os.getenv("STT_VAD_FILTER", "1") == "1"
AUDIO_URL_ALLOWED_HOSTS = tuple(
    h.strip().lower() for h in os.getenv("STT_AUDIO_URL_ALLOWED_HOSTS", "").split(",") if h.strip()
)
AUDIO_URL_MAX_REDIRECTS = max(0, suite_settings.get_int("STT_AUDIO_URL_MAX_REDIRECTS", 0))
DOWNLOAD_TIMEOUT = _env_float("STT_DOWNLOAD_TIMEOUT", 30)
DECODE_TIMEOUT = _env_float("STT_DECODE_TIMEOUT", 120)
# Demuxers ffmpeg may pick (it probes the content, whatever the URL says). Plain audio/AV containers only: a playlist
# or concat demuxer (hls, concat, ...) would open other resources named inside the audio. Names are ffmpeg's.
_INPUT_FORMATS_RAW = os.getenv("STT_INPUT_FORMATS", "wav,w64,mp3,ogg,flac,webm,matroska,mp4,m4a,aac,aiff,caf,amr,au")
INPUT_FORMATS = "" if _INPUT_FORMATS_RAW.strip().lower() == "none" else _INPUT_FORMATS_RAW.replace(" ", "")

SAMPLE_RATE = 16000  # Whisper's rate; uploads at other rates are resampled
ALLOWED_RATES = tuple(sorted({*DEFAULT_SAMPLE_RATES, 88200, 96000}))
VAD_FRAME = 512  # Silero's window at 16 kHz (32 ms)
STREAM_MAX_MESSAGE_BYTES = 1 << 20  # one binary frame; a second of audio is 32 KB
CAPABILITIES = ["stt"]

# Whisper's languages (faster_whisper.tokenizer._LANGUAGE_CODES), so a bad code is a 422 before the model loads.
LANGUAGES = frozenset(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy "  # noqa: SIM905
    "id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru "
    "sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh yue".split()
)


class LanguageError(ValueError):
    pass


def normalise_language(raw: str | None) -> str | None:
    """``None``/blank -> None (detect); ``en-US`` -> ``en``. Raises LanguageError for a code Whisper lacks."""
    if raw is None or not raw.strip():
        return None
    code = raw.strip().lower().replace("_", "-")
    if code not in LANGUAGES:
        code = code.split("-")[0]
    if code not in LANGUAGES:
        raise LanguageError(f"language {raw.strip()[:16]!r} is not one Whisper knows (an ISO 639-1 code such as 'en')")
    return code


# ── The model ─────────────────────────────────────────────────────────────────


class Backend(Protocol):
    """What the server needs from a model. ``WhisperBackend`` is the real one; tests pass a fake."""

    def load(self) -> None: ...  # onto DEVICE
    def to_cpu(self) -> None: ...
    def to_device(self) -> None: ...
    def free(self) -> None: ...
    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str | None,
        word_timestamps: bool,
        vad_filter: bool = False,
    ) -> dict: ...


def resample(samples: np.ndarray, rate: int, target: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 at *rate* -> *target*, through PyAV's resampler (faster-whisper's own decoder uses it)."""
    if rate == target:
        return np.ascontiguousarray(samples, dtype=np.float32)
    import av

    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(samples, dtype=np.float32)[None, :], format="flt", layout="mono"
    )
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target)
    out = [f.to_ndarray().reshape(-1) for f in [*resampler.resample(frame), *resampler.resample(None)]]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)


class WhisperBackend:
    def __init__(self) -> None:
        self._model = None

    def _weights(self) -> str:
        if MODEL_PATH:
            return MODEL_PATH
        from huggingface_hub import snapshot_download

        return snapshot_download(MODEL_REPO, revision=MODEL_REVISION)

    def load(self) -> None:
        from faster_whisper import WhisperModel

        path = self._weights()
        logger.info("stt_loading", model=MODEL_REPO, revision=MODEL_REVISION, device=DEVICE, compute_type=COMPUTE_TYPE)
        self._model = WhisperModel(path, device=DEVICE, compute_type=COMPUTE_TYPE, num_workers=CONCURRENCY)

    def to_cpu(self) -> None:
        if self._model is not None and DEVICE != "cpu":
            self._model.model.unload_model(to_cpu=True)

    def to_device(self) -> None:
        if self._model is not None and not self._model.model.model_is_loaded:
            self._model.model.load_model()

    def free(self) -> None:
        self._model = None
        gc.collect()

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        language: str | None,
        word_timestamps: bool,
        vad_filter: bool = False,
    ) -> dict:
        audio = resample(samples, sample_rate)
        segments, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=BEAM_SIZE,
            word_timestamps=word_timestamps,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )
        out = []
        for s in segments:  # a generator: the decoding happens here
            seg: dict[str, Any] = {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
            if word_timestamps:
                seg["words"] = [
                    {
                        "start": round(w.start, 3),
                        "end": round(w.end, 3),
                        "word": w.word,
                        "probability": round(w.probability, 4),
                    }
                    for w in (s.words or [])
                ]
            out.append(seg)
        return {
            "text": " ".join(s["text"] for s in out if s["text"]).strip(),
            "language": info.language,
            "language_probability": None if language else round(float(info.language_probability), 4),
            "duration": round(len(samples) / sample_rate, 3),
            "segments": out,
        }


#: Builds the backend on first load. Tests replace it.
backend_factory: Callable[[], Backend] = WhisperBackend


class ModelManager:
    """unloaded -> gpu <-> cpu -> unloaded, with leases and keep-alive timers (as the TTS engines)."""

    def __init__(self) -> None:
        self.keep_alive_gpu = KEEP_ALIVE_GPU
        self.keep_alive_cpu = KEEP_ALIVE_CPU
        self.state = ModelState.UNLOADED
        self.error: str | None = None
        self.backend: Backend | None = None
        self.last_used = 0.0
        self.active = 0
        self._lock = asyncio.Lock()
        self._evict_task: asyncio.Task | None = None
        self._transition: asyncio.Task | None = None

    @property
    def resident_device(self) -> bool:
        return DEVICE.startswith("cuda")

    async def _shielded(self, fn: Callable[[], None], ok: ModelState) -> None:
        """Run a load or move in a thread as its own task: a cancelled caller can't strand LOADING."""

        async def run() -> None:
            try:
                await asyncio.to_thread(fn)
            except BaseException as exc:
                self.state = ModelState.ERROR
                self.error = str(exc) or type(exc).__name__
                logger.error("stt_transition_failed", error=self.error)
                raise
            self.state, self.error = ok, None
            if self.active == 0 and not self._lock.locked():
                self.last_used = time.time()
                self._arm_evict()

        task = asyncio.create_task(run())
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        self._transition = task
        await asyncio.shield(task)

    async def _await_transition(self) -> None:
        task = self._transition
        if task is not None and not task.done():
            with contextlib.suppress(Exception):  # its own handler records the failure in self.state
                await asyncio.shield(task)

    async def _ensure_locked(self) -> None:
        await self._await_transition()
        if self.state == ModelState.GPU and self.backend is not None:
            return
        if self.state in (ModelState.UNLOADED, ModelState.ERROR) or self.backend is None:
            # A failed load or move leaves its backend partly on the GPU or in RAM: free it before building another.
            stale, self.backend = self.backend, None
            if stale is not None:
                try:
                    await asyncio.to_thread(stale.free)
                except Exception as exc:
                    logger.warning("stt_free_failed", error=str(exc) or type(exc).__name__)
            self.state = ModelState.LOADING
            try:
                self.backend = backend_factory()
            except Exception as exc:
                # Factory failure never reaches _shielded, which is what records ERROR for a failed load.
                self.state = ModelState.ERROR
                self.error = str(exc) or type(exc).__name__
                logger.error("stt_transition_failed", error=self.error)
                raise RuntimeError(f"stt model not ready (state {self.state.value})") from exc
            await self._shielded(self.backend.load, ModelState.GPU)
        elif self.state == ModelState.CPU:
            await self._shielded(self.backend.to_device, ModelState.GPU)
        if self.state != ModelState.GPU or self.backend is None:
            raise RuntimeError(f"stt model not ready (state {self.state.value})")

    async def ensure_loaded(self) -> None:
        """Load now without a lease (preload, /admin/wake)."""
        async with self._lock:
            await self._ensure_locked()
            self.last_used = time.time()
            if self.active == 0:
                self._arm_evict()

    async def acquire(self) -> Backend:
        async with self._lock:
            await self._ensure_locked()
            self.active += 1
            self.last_used = time.time()
            self._cancel_evict()
            return self.backend

    def release(self) -> None:
        self.active = max(0, self.active - 1)
        self.last_used = time.time()
        if self.active == 0:
            self._arm_evict()

    @asynccontextmanager
    async def lease(self):
        backend = await self.acquire()
        try:
            yield backend
        finally:
            self.release()

    async def evict(self) -> bool:
        """GPU -> host RAM. False while a lease is held or when there is nothing on the GPU."""
        async with self._lock:
            if self.active > 0:
                return False
            await self._await_transition()
            if self.state != ModelState.GPU or not self.resident_device or self.backend is None:
                return False
            await self._shielded(self.backend.to_cpu, ModelState.CPU)
        # The eviction loop goes on to its CPU phase itself; arming here would start a second, untracked loop.
        if self.active == 0 and asyncio.current_task() is not self._evict_task:
            self._arm_evict()
        return True

    async def unload(self, force: bool = False) -> bool:
        """Free the model. False while a lease is held or when free() fails; force waits (up to
        FORCE_UNLOAD_WAIT_S) for leases to drop.

        A lease holder still runs on its backend, so even a forced unload never frees it under them. The lock stays
        held while it waits, so no new lease or load starts in the meantime.
        """
        async with self._lock:
            if self.active > 0 and not force:
                return False
            deadline = time.monotonic() + FORCE_UNLOAD_WAIT_S
            while self.active > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            if self.active > 0:
                logger.warning("stt_unload_leased", active=self.active)
                return False
            await self._await_transition()
            self._cancel_evict()
            # Detach first: a free() that fails must not leave a half-freed backend marked GPU or CPU for the next
            # lease. ERROR (backend None) makes the next _ensure_locked build a fresh one, as after a failed load.
            backend, self.backend = self.backend, None
            try:
                if backend is not None:
                    await asyncio.to_thread(backend.free)
            except Exception as exc:
                self.state, self.error = ModelState.ERROR, str(exc) or type(exc).__name__
                logger.warning("stt_free_failed", error=self.error)
                return False
            self.state = ModelState.UNLOADED
            logger.info("stt_unloaded")
            return True

    def _cancel_evict(self) -> None:
        task = self._evict_task
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _arm_evict(self) -> None:
        self._cancel_evict()
        self._evict_task = asyncio.create_task(self._eviction_loop())

    async def _eviction_loop(self) -> None:
        try:
            if self.state == ModelState.GPU:
                if self.keep_alive_gpu < 0:
                    return
                if self.keep_alive_gpu > 0:
                    await asyncio.sleep(self.keep_alive_gpu)
                    if time.time() - self.last_used < self.keep_alive_gpu:
                        return
                if self.state == ModelState.GPU and self.resident_device and not await self.evict():
                    return
            elif self.state != ModelState.CPU:
                return
            if self.active > 0 or self.state not in (ModelState.CPU, ModelState.GPU):
                return
            if self.keep_alive_cpu < 0:
                return
            if self.keep_alive_cpu > 0:
                since = time.time()
                await asyncio.sleep(self.keep_alive_cpu)
                if self.last_used > since:
                    return
            await self.unload()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            # A failed move leaves the backend (maybe still on the GPU) in ERROR: free it rather than let this task
            # die with its exception unretrieved and nothing left to release the memory.
            logger.error("stt_eviction_failed", error=str(exc) or type(exc).__name__)
            with contextlib.suppress(Exception):
                await self.unload()


mgr = ModelManager()
_slots = asyncio.Semaphore(CONCURRENCY)
# Decoding (and /transcriptions' fetch), before a request takes a _slots permit: each holds up to MAX_UPLOAD_BYTES of
# audio, its decoded samples and maybe an ffmpeg process, so they are bounded too.
_intake = asyncio.Semaphore(MAX_DECODES)
DECODE_BUSY = "busy: every decode slot is taken"


async def take_intake() -> bool:
    """Wait (up to QUEUE_TIMEOUT_S) for an _intake permit. False when none came: answer 503."""
    try:
        await asyncio.wait_for(_intake.acquire(), timeout=QUEUE_TIMEOUT_S)
    except TimeoutError:
        return False
    return True


class Busy(Exception):
    pass


async def to_thread_to_the_end(fn: Callable[..., Any], *args: Any) -> Any:
    """``asyncio.to_thread``, except that a cancelled caller still waits for the thread to end before it re-raises.

    A thread can't be stopped, so a caller holding a permit for the work (an _intake or _slots permit, a lease) must
    not give it back while the thread still runs: repeated cancellations would run more threads than the permit
    bounds, or put another request (or an unload) on the backend beside it."""
    work = asyncio.ensure_future(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({work})
        if not work.cancelled():
            work.exception()  # retrieved: the caller was cancelled and has no use for it
        raise


async def run_transcription(
    samples: np.ndarray, rate: int, language: str | None, word_timestamps: bool, *, vad_filter: bool = False
) -> dict:
    """Wait (bounded) for a slot, take a lease and transcribe in a thread."""
    try:
        await asyncio.wait_for(_slots.acquire(), timeout=QUEUE_TIMEOUT_S)
    except TimeoutError:
        raise Busy() from None
    try:
        async with mgr.lease() as backend:
            # The slot and the lease are kept until the thread really ends, even when this request is cancelled.
            return await to_thread_to_the_end(backend.transcribe, samples, rate, language, word_timestamps, vad_filter)
    finally:
        _slots.release()


# ── App ───────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Registers gpu-tenant.yaml with argus-iris when ARGUS_GPU_BROKER_URL is set (a no-op otherwise), renews it, and
    # signs off on the way out. It never blocks startup or fails on the broker's account.
    async with aregistered(coordinator_from_env()):
        if PRELOAD:
            await mgr.ensure_loaded()
        yield
        await mgr.unload(force=True)


# Routes that already take ARGUS_ADMIN_TOKEN keep that check.
_CALLER_EXEMPT = frozenset(
    {
        "/admin/evict",
        "/admin/unload",
        "/admin/wake",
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
    title="argus-echo — Whisper STT", version="1.0.0", lifespan=lifespan, dependencies=[Depends(_require_caller)]
)

_FORM_SLACK = 1024 * 1024
_BODY_CAPS = {
    "/transcribe": lambda: MAX_UPLOAD_BYTES + _FORM_SLACK,
    "/transcriptions": lambda: (MAX_UPLOAD_BYTES * 4 // 3) + _FORM_SLACK,
}
app.add_middleware(BodyCap, path_caps=_BODY_CAPS, methods=("POST",), error_key="error")


def _error(status: int, message: str, retry_after: int | None = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(status_code=status, content={"error": message}, headers=headers)


def _model_failure(exc: RuntimeError) -> JSONResponse | None:
    text = str(exc).lower()
    if "out of memory" in text or "cuda" in text or "not ready" in text:
        logger.error("stt_model_error", error=str(exc))
        return _error(503, "the model is unavailable (loading failed or out of GPU memory)", retry_after=30)
    return None


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str | None = Form(None),
    word_timestamps: bool = Form(False),
    language_query: str | None = Query(None, alias="language"),
):
    # `language` as a form field, or as a query parameter (agent-composer's sidecar took it there, and rag-chat sends
    # it so); the form field wins when both are given.
    try:
        lang = normalise_language(language if language else language_query)
    except LanguageError as exc:
        return _error(422, str(exc))
    if mgr.state == ModelState.LOADING:
        return _error(503, "model loading", retry_after=10)
    # At most MAX_DECODES requests hold their audio in memory and decode at once, across both routes (see _intake).
    # Taken before the upload is read: read_upload copies up to MAX_UPLOAD_BYTES into memory, and any number of
    # requests could do that at once if only the decode were bounded. (The multipart parser has already spooled the
    # body to disk, so a slow sender holds no permit.)
    if not await take_intake():
        return _error(503, DECODE_BUSY, retry_after=5)
    try:
        data = await read_upload(audio, MAX_UPLOAD_BYTES, what="audio")
        # WAV/FLAC through open_audio; anything else (a browser's webm/opus recording, mp3, ...) through ffmpeg,
        # reading only the audio (a pipe, or a private temp file for MP4) and only with a demuxer in
        # STT_INPUT_FORMATS, as /transcriptions does.
        samples, rate = await to_thread_to_the_end(decode_audio_bytes, data)
    except TooLarge as exc:
        return _error(413, str(exc))
    except BadInput as exc:
        return _error(400, str(exc))
    finally:
        _intake.release()
    del data
    try:
        return await run_transcription(samples, rate, lang, word_timestamps)
    except Busy:
        return _error(503, "busy: every transcription slot is taken", retry_after=5)
    except RuntimeError as exc:
        failure = _model_failure(exc)
        if failure is None:
            raise
        return failure


# ── POST /transcriptions (from a URL or base64; agent-composer's JSON route) ──

AUDIO_URL_REJECTED = "audio_url is not an allowed http(s) URL"
AUDIO_URL_FAILED = "Could not download audio_url"
#: Tests replace these: a resolver (host, port) -> addresses for afetch, and an httpx transport.
audio_url_resolver: Callable[[str, int], list[str]] | None = None
audio_url_transport: Any = None
# argus_cortex.net's UrlRefused reasons for a fetch that was allowed but failed (502); every other refusal is a 400.
# cortex gives no structured reason, so these match its messages: test_transcriptions.py's
# CortexReasonsTest triggers each one through the real afetch, so a reworded message fails CI, not production.
_UPSTREAM_FAILURES = (
    "could not fetch",
    "could not connect",
    "the fetch took longer",
    "more than",  # ... redirects
    "a redirect without",
    "the response has an unsupported",
    "the response body could not",
)


class TranscriptionsRequest(BaseModel):
    """composer's body; unknown fields are ignored, as composer did."""

    audio_url: str | None = None
    audio_base64: str | None = None
    language: str | None = None


class AudioURLError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _max_body_bytes() -> int:
    """The JSON body: base64 of MAX_UPLOAD_BYTES plus room for the URL, the language and the JSON around them."""
    return 4 * ((MAX_UPLOAD_BYTES + 2) // 3) + 64 * 1024


async def fetch_audio_url(url: str) -> bytes:
    """The body of *url* under argus-cortex's SSRF policy, capped at MAX_UPLOAD_BYTES. AudioURLError otherwise:
    413 over the cap, 400 for a URL that may not be fetched, 502 when the fetch itself fails. The reason is logged;
    the client gets a generic message (no resolved address, no upstream status)."""
    try:
        reply = await afetch(
            url,
            allow_hosts=AUDIO_URL_ALLOWED_HOSTS,
            timeout=DOWNLOAD_TIMEOUT,
            deadline=DOWNLOAD_TIMEOUT,
            max_bytes=MAX_UPLOAD_BYTES,
            max_redirects=AUDIO_URL_MAX_REDIRECTS,
            resolve=audio_url_resolver,
            transport=audio_url_transport,
        )
    except UrlRefused as exc:
        reason = str(exc)
        logger.warning("stt_audio_url_refused", reason=reason)
        if reason.startswith("the response is larger than"):
            raise AudioURLError(413, f"audio is larger than {MAX_UPLOAD_BYTES} bytes") from None
        # Allowed, but the fetch failed: unreachable, too slow, redirected, or a body that can't be read. (Prefixes:
        # a reason that names the host starts with it, and a host has no spaces.)
        if reason.startswith(_UPSTREAM_FAILURES):
            raise AudioURLError(502, AUDIO_URL_FAILED) from None
        raise AudioURLError(400, AUDIO_URL_REJECTED) from None
    if reply.status != 200:
        logger.warning("stt_audio_url_fetch_failed", status=reply.status)
        raise AudioURLError(502, AUDIO_URL_FAILED)
    return reply.body


def _is_wav_or_flac(data: bytes) -> bool:
    return (data[:4] == b"RIFF" and data[8:12] == b"WAVE") or data[:4] == b"fLaC"


def _is_iso_bmff(data: bytes) -> bool:
    """MP4, M4A, MOV, 3GP: an ISO base media file starts with a box whose type, at byte 4, is ``ftyp``; an older
    QuickTime .mov may start with ``wide``, ``free``, ``skip``, ``mdat`` or ``moov`` instead."""
    return data[4:8] in (b"ftyp", b"wide", b"free", b"skip", b"mdat", b"moov")


def ffmpeg_decode(data: bytes) -> np.ndarray:
    """Any audio ffmpeg can demux with a format in INPUT_FORMATS -> 16 kHz mono float32, at most MAX_SECONDS.

    The bytes go in on stdin and the only protocol ffmpeg may open is ``pipe``, so nothing in them (a playlist, a
    reference) can make it read a file or the network. Output stops just past MAX_SECONDS (``-t``), so a long or
    lying stream costs no more than the cap. TooLarge past the cap, BadInput when ffmpeg can't decode it.

    MP4/M4A/MOV (ISO BMFF: ``ftyp`` at byte 4) is the exception. Its index (``moov``) usually comes after the audio
    (ffmpeg's and most recorders' default without faststart), and the demuxer has to seek back to it, which it
    can't on a pipe. Those bytes go to a private temporary file (a 0700 directory, removed afterwards) that ffmpeg
    reads with only the ``file`` protocol and ``-enable_drefs 0`` (an MP4's external data references stay unread:
    ffmpeg's default, set explicitly). No other path is named to it, and the format whitelist still applies."""
    limit = int(MAX_SECONDS * SAMPLE_RATE)
    head = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-format_whitelist", INPUT_FORMATS]
    tail = [
        "-map", "0:a:0", "-t", f"{MAX_SECONDS + 0.1:.3f}",
        "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
    ]  # fmt: skip
    try:
        if _is_iso_bmff(data):
            with tempfile.TemporaryDirectory(prefix="stt-decode-") as tmp:
                path = os.path.join(tmp, "input")
                with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as fh:
                    fh.write(data)
                cmd = head + ["-protocol_whitelist", "file", "-enable_drefs", "0", "-i", f"file:{path}"] + tail
                proc = subprocess.run(
                    cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=DECODE_TIMEOUT, check=False
                )
        else:
            cmd = head + ["-protocol_whitelist", "pipe", "-i", "pipe:0"] + tail
            proc = subprocess.run(cmd, input=data, capture_output=True, timeout=DECODE_TIMEOUT, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("stt_decode_failed", error=str(exc)[:300])
        raise BadInput("could not decode the audio") from None
    if proc.returncode != 0:
        logger.warning("stt_decode_failed", code=proc.returncode, error=proc.stderr.decode(errors="replace")[-300:])
        raise BadInput("could not decode the audio")
    samples = np.frombuffer(proc.stdout[: len(proc.stdout) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) > limit:
        raise TooLarge(f"audio at {SAMPLE_RATE} Hz", limit, "frames")
    if len(samples) == 0:
        raise BadInput("audio has no samples")
    return samples


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """WAV/FLAC through open_audio (as /transcribe); anything else through ffmpeg when INPUT_FORMATS allows it.

    A WAV or FLAC that open_audio refuses (a sample rate outside ALLOWED_RATES, say 12 kHz) goes to ffmpeg
    too when INPUT_FORMATS allows it, as agent-composer's sidecar decoded it. TooLarge (over the duration cap) is
    final: ffmpeg would stop at the same cap."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise TooLarge("audio", MAX_UPLOAD_BYTES)
    if _is_wav_or_flac(data) or not INPUT_FORMATS:
        try:
            clip = open_audio(
                data, max_seconds=MAX_SECONDS, allowed_rates=ALLOWED_RATES, max_bytes=MAX_UPLOAD_BYTES, mono=True
            )
        except BadInput as exc:
            if not (INPUT_FORMATS and _is_wav_or_flac(data)):
                raise
            logger.info("stt_open_audio_refused_trying_ffmpeg", reason=str(exc)[:200])
            return ffmpeg_decode(data), SAMPLE_RATE
        return clip.samples, clip.sample_rate
    return ffmpeg_decode(data), SAMPLE_RATE


@app.post("/transcriptions")
async def transcriptions(request: Request):
    """Transcribe from a URL or base64 (agent-composer's whisper sidecar route, imported): a JSON body with ``audio_url``
    (fetched here) or ``audio_base64``, and ``{text, language, duration_seconds, confidence}`` back."""
    try:
        body = await read_body(request, _max_body_bytes(), what="request body")
    except TooLarge as exc:
        return _error(413, str(exc))
    except BadInput as exc:
        return _error(400, str(exc))
    try:
        req = TranscriptionsRequest.model_validate_json(body)
    except ValidationError:
        return _error(422, "the body must be a JSON object with audio_url or audio_base64 (strings) and language")
    del body
    if req.audio_url and req.audio_base64:
        return _error(422, "Provide audio_url or audio_base64, not both")
    if not req.audio_url and not req.audio_base64:
        return _error(400, "audio_url or audio_base64 is required")
    try:
        lang = normalise_language(req.language)
    except LanguageError as exc:
        return _error(422, str(exc))
    if mgr.state == ModelState.LOADING:
        return _error(503, "model loading", retry_after=10)

    # At most MAX_DECODES requests fetch and decode at once (each holds its audio, its samples and maybe an ffmpeg
    # process); the rest wait like a transcription slot does, then 503.
    if not await take_intake():
        return _error(503, DECODE_BUSY, retry_after=5)
    try:
        if req.audio_url:
            data = await fetch_audio_url(req.audio_url)
        else:
            data = await to_thread_to_the_end(
                functools.partial(decode_base64, req.audio_base64, MAX_UPLOAD_BYTES, what="audio_base64")
            )
        req = None  # drop the base64 text before decoding
        samples, rate = await to_thread_to_the_end(decode_audio_bytes, data)
    except AudioURLError as exc:
        return _error(exc.status, exc.message)
    except TooLarge as exc:
        return _error(413, str(exc))
    except BadInput as exc:
        return _error(400, str(exc))
    finally:
        _intake.release()
    del data
    try:
        result = await run_transcription(samples, rate, lang, False, vad_filter=VAD_FILTER)
    except Busy:
        return _error(503, "busy: every transcription slot is taken", retry_after=5)
    except RuntimeError as exc:
        failure = _model_failure(exc)
        if failure is None:
            raise
        return failure
    prob = result.get("language_probability")
    return {
        "text": result["text"],
        "language": result["language"] or "en",
        "duration_seconds": round(float(result["duration"]), 3),
        # faster-whisper's language probability, as composer reported it (1.0 when the language was given).
        "confidence": round(float(prob), 4) if prob is not None else 1.0,
    }


# ── Streaming ─────────────────────────────────────────────────────────────────


class Endpointer:
    """Cuts a stream of per-frame speech probabilities into utterances.

    ``feed`` returns "start" on the frame that opens an utterance (after ``min_speech`` speech frames),
    "end" on the frame that closes one (``min_silence`` frames below the lower threshold, or ``max_frames``
    in the utterance), else None. Hysteresis as Silero's own: speech above ``threshold``, silence below
    ``threshold - 0.15``."""

    def __init__(self, *, threshold: float, min_speech: int, min_silence: int, max_frames: int) -> None:
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self.min_speech = max(1, min_speech)
        self.min_silence = max(1, min_silence)
        self.max_frames = max(self.min_speech + 1, max_frames)
        self.in_speech = False
        self._speech_run = 0
        self._silence_run = 0
        self._frames = 0

    def feed(self, prob: float) -> str | None:
        if not self.in_speech:
            self._speech_run = self._speech_run + 1 if prob >= self.threshold else 0
            if self._speech_run >= self.min_speech:
                self.in_speech, self._silence_run, self._frames = True, 0, self._speech_run
                return "start"
            return None
        self._frames += 1
        if prob < self.neg_threshold:
            self._silence_run += 1
        elif prob >= self.threshold:
            self._silence_run = 0
        if self._silence_run >= self.min_silence or self._frames >= self.max_frames:
            self.in_speech, self._speech_run = False, 0
            return "end"
        return None


class SileroStream:
    """Silero VAD (the ONNX model faster-whisper ships) run one 512-sample frame at a time, keeping the
    recurrent state and the 64-sample context between frames, as faster_whisper.vad does within one call."""

    _session = None

    def __init__(self) -> None:
        if SileroStream._session is None:
            from faster_whisper.vad import get_vad_model

            SileroStream._session = get_vad_model().session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame.reshape(1, -1)], axis=1).astype(np.float32)
        out, self.h, self.c = self._session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = frame.reshape(1, -1)[:, -64:]
        return float(np.asarray(out).reshape(-1)[0])


#: Builds a per-stream VAD (a callable: one float32 frame of VAD_FRAME samples -> speech probability). Tests replace it.
vad_factory: Callable[[], Callable[[np.ndarray], float]] = SileroStream


def _shift(result: dict, offset: float) -> dict:
    for seg in result.get("segments", []):
        seg["start"] = round(seg["start"] + offset, 3)
        seg["end"] = round(seg["end"] + offset, 3)
        for w in seg.get("words") or []:
            w["start"] = round(w["start"] + offset, 3)
            w["end"] = round(w["end"] + offset, 3)
    return result


_sessions = 0


@app.websocket("/transcribe/stream")
async def transcribe_stream(ws: WebSocket):
    global _sessions
    await ws.accept()
    if _sessions >= STREAM_MAX_SESSIONS:
        await ws.send_json({"type": "error", "error": "busy: too many open streams"})
        await ws.close(code=1013)
        return
    _sessions += 1
    try:
        await _stream(ws)
    except WebSocketDisconnect:
        pass
    finally:
        _sessions -= 1


async def _stream(ws: WebSocket) -> None:
    frame_s = VAD_FRAME / SAMPLE_RATE
    endpointer = Endpointer(
        threshold=VAD_THRESHOLD,
        min_speech=round(0.25 / frame_s),
        min_silence=round(STREAM_MIN_SILENCE_MS / 1000 / frame_s),
        max_frames=round(STREAM_MAX_UTTERANCE_S / frame_s),
    )
    # The frames that confirmed the onset, plus 200 ms before it, so the first word is not clipped.
    preroll_frames = endpointer.min_speech + round(0.2 / frame_s)
    vad = vad_factory()
    language: str | None = None
    word_timestamps = False
    started = False
    pending = b""
    frames_seen = 0
    recent: list[np.ndarray] = []  # frames before speech, kept as pre-roll
    utterance: list[np.ndarray] = []
    utt_start_frame = 0
    last_partial_frames = 0

    await ws.send_json(
        {
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "audio_format": "pcm_s16le",
            "channels": 1,
            "min_silence_ms": STREAM_MIN_SILENCE_MS,
            "max_utterance_s": STREAM_MAX_UTTERANCE_S,
        }
    )

    async def send_error(message: str) -> None:
        await ws.send_json({"type": "error", "error": message})
        await ws.close(code=1011)

    async def run(samples: list[np.ndarray], *, partial: bool = False) -> dict | None:
        """A transcript, or None once the stream is closed with an error. A partial that finds no slot raises Busy
        instead: it is best effort, so the caller skips it and the stream, with its utterance, goes on."""
        try:
            return await run_transcription(np.concatenate(samples), SAMPLE_RATE, language, word_timestamps)
        except Busy:
            if partial:
                raise
            await send_error("busy: every transcription slot is taken")
        except RuntimeError as exc:
            if _model_failure(exc) is None:
                raise
            await send_error("the model is unavailable (loading failed or out of GPU memory)")
        return None

    async def finish() -> bool:
        nonlocal utterance
        start = utt_start_frame * frame_s
        end = (utt_start_frame + len(utterance)) * frame_s
        result = await run(utterance)
        utterance = []
        if result is None:
            return False
        await ws.send_json({"type": "final", "start": round(start, 3), "end": round(end, 3), **_shift(result, start)})
        return True

    async def step(frame: np.ndarray) -> bool:
        nonlocal utterance, utt_start_frame, recent, frames_seen, last_partial_frames
        event = endpointer.feed(vad(frame))
        if endpointer.in_speech or event == "end":
            if event == "start":
                utterance = [*recent, frame]
                utt_start_frame = frames_seen - len(recent)
                recent = []
                last_partial_frames = 0
            else:
                utterance.append(frame)
        else:
            recent.append(frame)
            if len(recent) > preroll_frames:
                recent.pop(0)
        frames_seen += 1
        if event == "end":
            return await finish()
        return True

    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return
        if msg.get("text") is not None:
            try:
                ctl = json.loads(msg["text"])
                kind = ctl.get("type")
            except (ValueError, AttributeError):
                await send_error("text frames must be JSON control messages")
                return
            if kind == "start" and not started:
                try:
                    language = normalise_language(ctl.get("language"))
                except LanguageError as exc:
                    await send_error(str(exc))
                    return
                word_timestamps = bool(ctl.get("word_timestamps", False))
                started = True
                continue
            if kind == "end":
                if pending:
                    pad = 2 * VAD_FRAME - len(pending)
                    frame = np.frombuffer(pending + b"\x00" * pad, dtype="<i2").astype(np.float32) / 32768.0
                    pending = b""
                    if not await step(frame):
                        return
                if utterance and not await finish():
                    return
                await ws.close(code=1000)
                return
            await send_error(f"unknown or misplaced control message {str(kind)[:32]!r}")
            return
        data = msg.get("bytes") or b""
        if len(data) > STREAM_MAX_MESSAGE_BYTES:
            await send_error(f"a binary frame is at most {STREAM_MAX_MESSAGE_BYTES} bytes")
            return
        started = True
        pending += data
        n = len(pending) // (2 * VAD_FRAME)
        if not n:
            continue
        pcm = np.frombuffer(pending[: n * 2 * VAD_FRAME], dtype="<i2").astype(np.float32) / 32768.0
        pending = pending[n * 2 * VAD_FRAME :]
        for frame in pcm.reshape(n, VAD_FRAME):
            if not await step(frame):
                return
        if endpointer.in_speech and STREAM_PARTIAL_S > 0 and utterance:
            frames_in = len(utterance)
            if (frames_in - last_partial_frames) * frame_s >= STREAM_PARTIAL_S:
                last_partial_frames = frames_in
                try:
                    result = await run(utterance, partial=True)
                except Busy:
                    logger.info("stream_partial_skipped_busy", frames=frames_in)
                    continue  # the next partial, or the final, tries again
                if result is None:
                    return
                await ws.send_json(
                    {"type": "partial", "start": round(utt_start_frame * frame_s, 3), "text": result["text"]}
                )


# ── Health and admin (argus-cortex resident contract) ────────────────────────


def _idle_s() -> float | None:
    if not mgr.last_used or mgr.active:
        return None
    return round(time.time() - mgr.last_used, 1)


def _gpu_block() -> dict:
    free = None
    if DEVICE.startswith("cuda"):
        with contextlib.suppress(Exception):  # NVML is optional; /health omits the figure without it
            from argus_cortex.gpu import free_vram_mb

            free = free_vram_mb()
    return {
        "loaded": mgr.state in (ModelState.CPU, ModelState.GPU),
        "model_state": mgr.state.value,
        "idle_s": _idle_s(),
        "free_vram_mb": free,
    }


# What shapes the transcript besides the weights and the code: two builds of one revision can install different
# libraries (#32), so /health names them. CTranslate2 bundles no CUDA; the pip-installed cuBLAS and cuDNN are listed.
RUNTIME_PACKAGES = ("faster-whisper", "ctranslate2", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "numpy")


@functools.lru_cache(maxsize=1)
def _runtime() -> dict:
    """``/health``'s ``image.runtime``: ``{name: version or None}`` for python and RUNTIME_PACKAGES, read once."""
    import importlib.metadata
    import platform

    out: dict = {"python": platform.python_version()}
    for name in RUNTIME_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _health_fields() -> dict:
    """Whisper's own ``/health`` fields, beside ServiceHealth's."""
    body = {
        "engine": "whisper",
        "languages": sorted(LANGUAGES),  # what `language` may be; absent, the language is detected
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "model_state": mgr.state.value,
        "busy": mgr.active > 0,
        "idle_s": _idle_s(),
        "keep_alive_gpu": KEEP_ALIVE_GPU,
        "keep_alive_cpu": KEEP_ALIVE_CPU,
        "streams": _sessions,
        "gpu": _gpu_block(),
        # The release and revision baked in at build time, and the runtime libraries; a container can't see its own
        # image digest.
        "image": {"version": ECHO_VERSION, "revision": ECHO_REVISION, "runtime": _runtime()},
    }
    if mgr.state == ModelState.ERROR:
        body["error"] = mgr.error
    return body


async def _health_unready() -> dict | None:
    """The body of a ``503`` from ``/health``, or None while the engine serves: ``{"status": "loading"}`` while the
    model loads, the body Whisper has always sent then (not ServiceHealth)."""
    return {"status": "loading"} if mgr.state == ModelState.LOADING else None


async def _model_check() -> DependencyCheck:
    """A model that failed to load makes the engine ``degraded`` (still 200: the next request retries the load)."""
    failed = mgr.state == ModelState.ERROR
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
# peer) with ResidentHealth's fields and the engine's own beside it. No readiness=: the 503s stay the ones above,
# which the container healthcheck reads. The check only reads state, so it is not cached.
app.add_middleware(_UnreadyHealth)
install_health(
    app,
    service="argus-echo",
    version=ECHO_VERSION,
    build=ECHO_REVISION,
    capabilities=CAPABILITIES,  # the echo contracts this engine serves (docs/api.md)
    checks={"model": _model_check},
    extra=_health_fields,
    check_ttl_s=0,
)


# /admin/* needs `Authorization: Bearer <ARGUS_ADMIN_TOKEN>` (argus-cortex's admin_bearer). With the token unset the
# routes are closed (503) unless the suite's one dev opt-out applies: ARGUS_ADMIN_INSECURE is exactly 1, the server
# listens on loopback (UVICORN_HOST; unset counts as every interface, which is what the image sets) and
# ARGUS_PUBLISHED_BIND is set and loopback. It never applies in a container. A set token always wins. All of it is
# read per request, so rotating the token needs no restart. The same rule holds on every argus-echo engine.
def _listen_host() -> str:
    return os.environ.get("UVICORN_HOST", "0.0.0.0")


_require_admin = admin_bearer(listen_host=_listen_host)


if not os.environ.get("ARGUS_ADMIN_TOKEN", "").strip():
    logger.warning(
        "admin_token_unset",
        admin_routes="open (ARGUS_ADMIN_INSECURE)"
        if admin_insecure_refusal(_listen_host()) is None
        else "refused with 503",
        hint="set ARGUS_ADMIN_TOKEN to the suite's shared value",
    )


def _busy() -> JSONResponse:
    return JSONResponse(
        status_code=409, content={"status": "busy", "active": mgr.active, "model_state": mgr.state.value}
    )


@app.post("/admin/evict", dependencies=[Depends(_require_admin)])
async def admin_evict():
    was_gpu = mgr.state == ModelState.GPU
    if not await mgr.evict() and mgr.active:
        return _busy()
    return {
        "status": "evicted",
        "unloaded": was_gpu and mgr.state == ModelState.CPU,
        "model_state": mgr.state.value,
        "gpu": _gpu_block(),
    }


@app.post("/admin/unload", dependencies=[Depends(_require_admin)])
async def admin_unload():
    was_loaded = mgr.state in (ModelState.CPU, ModelState.GPU)
    unloaded = await mgr.unload()
    if not unloaded and mgr.active:
        return _busy()
    return {
        "status": "unloaded" if unloaded else "error",
        "unloaded": was_loaded and unloaded,
        "model_state": mgr.state.value,
        "gpu": _gpu_block(),
    }


@app.post("/admin/wake", dependencies=[Depends(_require_admin)])
async def admin_wake():
    await mgr.ensure_loaded()
    return {"status": "ready", "unloaded": None, "model_state": mgr.state.value, "gpu": _gpu_block()}
