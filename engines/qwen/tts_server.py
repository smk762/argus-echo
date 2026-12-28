"""
Qwen3-TTS server — FastAPI, port 8031.

argus-echo's Qwen3-TTS engine. Speaks the same HTTP contract as the Miso and
XTTS engines, and adds built-in speakers steered by instructions (`instruction`,
`emotion`, `voice_description`) from the CustomVoice model. qwen-tts applies
instructions only on the 1.7B model; a `voice_description` on 0.6B is a 422.

Loads two model variants:
  - Base: voice cloning from reference audio
  - CustomVoice: predefined speakers + instruction-based emotion

GPU memory lifecycle (three-state, like ModernBERT):
  unloaded → gpu → cpu

  The first request loads with device_map set to TTS_DEVICE. Loading onto
  CPU and then calling Module.to("cuda") leaves Accelerate dispatch hooks
  in place: weights report cuda but generation runs tens of times slower
  than real time. The CPU copy is only produced later, by .to("cpu") of a
  model that was loaded on CUDA, which stays on the fast path when promoted
  again. After TTS_KEEP_ALIVE_GPU seconds of idle the models demote to CPU,
  freeing VRAM for other services. After a further TTS_KEEP_ALIVE_CPU
  seconds on CPU they are fully unloaded.

Env vars:
  TTS_MODEL_SIZE       — "0.6b" (default) or "1.7b"
  TTS_DEVICE           — "cuda:0" (default) or "cpu"
  TTS_LOAD_MODELS      — "both" (default), "custom_voice", or "base"
  TTS_PRELOAD          — "0" (default) lazy-load on first request;
                          "1" to load into GPU at startup
  TTS_KEEP_ALIVE_GPU   — seconds on GPU after last request before demoting
                          to CPU.  -1 = forever, 0 = immediate.  Default 120.
  TTS_KEEP_ALIVE_CPU   — seconds on CPU after GPU eviction before full
                          unload.  -1 = forever, 0 = immediate.  Default 600.
  TTS_CHECKPOINT_ROOT  — directory of fine-tuned checkpoints POST /admin/load may
                          load (unset: the route answers 503). See docs/qwen.md.
  TTS_RNG_WAIT_S       — seconds a generation waits for the sampler while a seeded
                          one holds it before it is answered 503 (default 60; 0
                          waits for ever)
  TTS_GENERATION_THREADS — threads that run generations (default 8). Generations
                          wait for the sampler there, never in the pool every
                          other to_thread call shares
  ECHO_VERSION / ECHO_REVISION — the image's release and git revision (build
                          args), reported in /health as ``image``
  S3_ENDPOINT_URL      — MinIO/S3 endpoint
  S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY / S3_BUCKET_NAME / S3_PUBLIC_URL
"""

import asyncio
import contextlib
import contextvars
import functools
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import threading
import time
import traceback
import uuid
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

import structlog
from argus_cortex import ModelState, clamp01
from argus_cortex import settings as suite_settings
from argus_cortex.auth import admin_bearer, check_bearer
from argus_cortex.fs import PathRefused, safe_join
from argus_cortex.gpu import aregistered, coordinator_from_env

# sha256 memoized by resolved path and stat fingerprint (LRU, 256 paths): a reload of unchanged files (after an
# idle unload) is not hashed again.
from argus_cortex.hashing import sha256_cached as _sha256
from argus_cortex.limits import DEFAULT_SAMPLE_RATES, BadInput, TooLarge, open_audio, read_upload
from argus_cortex.net import is_loopback_host
from argus_cortex.service import DependencyCheck, install_health
from declared import API_TOKEN, CLONE_INSECURE, CLONE_TOKENS, REQUIRE_CONSENT
from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect, HTTPConnection, Request

logger = structlog.get_logger(__name__)

# Values the suite's services share (HF_TOKEN, the S3 credentials, ARGUS_ADMIN_TOKEN) may live in argus-cortex's suite
# file (/etc/argus/suite.env in a container). Copy the ones this process was not given into the environment before
# anything below, or a library, reads it. What the environment already sets wins; no file, nothing happens.
suite_settings.apply()

# ── Configuration ────────────────────────────────────────────────────────────


def _normalise_model_size(raw_size: str) -> str:
    normalised = raw_size.strip().lower()
    if normalised not in {"1.7b", "0.6b"}:
        raise ValueError("TTS_MODEL_SIZE must be one of: 1.7b, 1.7B, 0.6b, 0.6B")
    return normalised


MODEL_SIZE = _normalise_model_size(os.getenv("TTS_MODEL_SIZE", "0.6b"))
DEVICE = os.getenv("TTS_DEVICE", "cuda:0")
LOAD_MODELS = os.getenv("TTS_LOAD_MODELS", "both")
# Used when a request names no speaker, clone, or voice description.
# A request `speaker` always wins.
DEFAULT_SPEAKER = os.getenv("TTS_DEFAULT_SPEAKER", "").strip()
PRELOAD = os.getenv("TTS_PRELOAD", "0") == "1"
KEEP_ALIVE_GPU: float = float(os.getenv("TTS_KEEP_ALIVE_GPU", "120"))
KEEP_ALIVE_CPU: float = float(os.getenv("TTS_KEEP_ALIVE_CPU", "600"))
# Fine-tuned checkpoints POST /admin/load may load, one directory each (see _resolve_checkpoint).
CHECKPOINT_ROOT: str = os.getenv("TTS_CHECKPOINT_ROOT", "").strip()
RNG_WAIT_S: float = float(os.getenv("TTS_RNG_WAIT_S", "60"))
GENERATION_THREADS: int = max(1, int(os.getenv("TTS_GENERATION_THREADS", "8")))
# The image's identity, baked in at build time (release.yml); None for a local build.
ECHO_VERSION: str | None = os.getenv("ECHO_VERSION", "").strip() or None
ECHO_REVISION: str | None = os.getenv("ECHO_REVISION", "").strip() or None
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
# No default credentials: a deployment that forgot them must not run on MinIO's
# well-known root account. See _require_s3_credentials().
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "").strip()
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "").strip()
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "voice")
# Empty (unset, or compose passing an empty one) means the endpoint and bucket: see _s3_public_url().
S3_PUBLIC_URL = os.getenv("S3_PUBLIC_URL", "").strip()

# Cap autoregressive codec-token generation. The talker default
# (max_new_tokens=4096 ≈ 340s @12Hz) with do_sample=True can occasionally fail
# to emit EOS and run away, producing minute-long synthesis for a short clip.
# 0 = auto-size from text length; >0 = fixed cap.
TTS_MAX_NEW_TOKENS = int(os.getenv("TTS_MAX_NEW_TOKENS", "0"))
TTS_MAX_NEW_TOKENS_CEILING = int(os.getenv("TTS_MAX_NEW_TOKENS_CEILING", "1024"))

# Upload bounds for /clone-voice and /analyze-clips (413 past either), read
# through argus-cortex's read_upload so an oversized clip costs no more than the cap.
MAX_CLIPS: int = int(os.getenv("TTS_MAX_CLIPS", "16"))
CLIP_MAX_BYTES: int = int(os.getenv("TTS_CLIP_MAX_BYTES", str(16 * 1024 * 1024)))
# Each clip is decoded through argus-cortex's open_audio: WAV or FLAC (sniffed from the magic bytes), 1 or 2
# channels, 8 to 96 kHz and at most this long (400 or 413 otherwise), checked from the header before any sample is
# decoded and with decoding stopped at the cap, so a small FLAC of hours of silence costs no more than the cap.
CLIP_MAX_SECONDS: float = float(os.getenv("TTS_CLIP_MAX_SECONDS", "60"))
CLIP_RATES = tuple(sorted({*DEFAULT_SAMPLE_RATES, 88200, 96000}))
# /analyze-clips score (0-100) below which a clip is not recommended.
ANALYZE_SCORE_THRESHOLD: float = float(os.getenv("TTS_ANALYZE_THRESHOLD", "60"))

MODEL_IDS = {
    "1.7b": {
        "base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "custom_voice": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    },
    "0.6b": {
        "base": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "custom_voice": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    },
}
# Hub commits for the stock weights. Override with TTS_MODEL_REVISION_<SIZE>_<SLOT> if you pin a different snapshot.
MODEL_REVISIONS = {
    "1.7b": {
        "base": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "custom_voice": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    },
    "0.6b": {
        "base": "5d83992436eae1d760afd27aff78a71d676296fc",
        "custom_voice": "85e237c12c027371202489a0ec509ded67b5e4b5",
    },
}

EMOTION_TO_INSTRUCTION: dict[str, str] = {
    "happy": "speak happily and enthusiastically",
    "sad": "speak softly with a melancholic tone",
    "excited": "speak with high energy and excitement",
    "flirty": "speak warmly and playfully",
    "calm": "speak calmly and soothingly",
    "neutral": "",
}

ISO_TO_LANGUAGE: dict[str, str] = {
    "auto": "auto",
    "zh": "chinese",
    "en": "english",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "pt": "portuguese",
    "ru": "russian",
    "es": "spanish",
    "chinese": "chinese",
    "english": "english",
    "french": "french",
    "german": "german",
    "italian": "italian",
    "japanese": "japanese",
    "korean": "korean",
    "portuguese": "portuguese",
    "russian": "russian",
    "spanish": "spanish",
}

# Reverse mapping: full language name → ISO 639-1 code
_LANGUAGE_TO_ISO: dict[str, str] = {
    "auto": "auto",
    "chinese": "zh",
    "english": "en",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
}

# Native language (ISO 639-1) of each Qwen3-TTS CustomVoice speaker, from the model card. The model doesn't
# report it; GET /speakers says null for a speaker missing here rather than guess. Keys are lowercase.
SPEAKER_NATIVE_LANGUAGE: dict[str, str] = {
    "vivian": "zh",
    "serena": "zh",
    "uncle_fu": "zh",
    "dylan": "zh",
    "eric": "zh",
    "ryan": "en",
    "aiden": "en",
    "ono_anna": "ja",
    "sohee": "ko",
}

# The optional /synthesise fields Qwen applies, listed in /health as `honoured_fields`; it accepts and ignores the
# contract's other one (device). The instruction fields drop out on the 0.6B CustomVoice model, which ignores
# instructions (see _honoured_fields).
HONOURED_FIELDS = [
    "voice_clone_id",
    "speaker",
    "language",
    "voice_description",
    "instruction",
    "emotion",
    "speed",
    "seed",
]
_INSTRUCTION_FIELDS = ("voice_description", "instruction", "emotion")

_CLONE_CACHE_MAX = 50

# Names this engine in /health and in every clone's meta.json.
_ENGINE = "qwen-tts"

# A clone's id is its S3 prefix (voice_clones/<id>/): one plain path segment,
# the same rule as the Miso and XTTS engines.
_COMPANION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_COMPANION_ID_ERROR = "companion_id must be 1-64 characters of A-Z, a-z, 0-9, '_' or '-'"

# A Qwen prompt is tens of KB (a speaker embedding plus, in ICL mode,
# the reference's codec tokens); these caps leave ample room.
_MAX_PROMPT_BYTES = 16 * 1024 * 1024
_MAX_META_BYTES = 64 * 1024
_MAX_SPK_EMBEDDING = 8192
_MAX_REF_CODE_NUMEL = 4_000_000
_MAX_REF_TEXT_CHARS = 10_000
# The 12 Hz speech tokenizer's codec (qwen-tts 0.1.1, Qwen3TTSTokenizerV2Config): an ICL ref_code is (frames, 16) and
# each column indexes an nn.Embedding of 2048 codes. A code outside [0, 2048) is a device-side assert on CUDA, which
# breaks the CUDA context for every later request, so a stored clone's codes are range-checked before they're used.
_CODEC_CODEBOOKS = 16
_CODEC_CODEBOOK_SIZE = 2048

# ── GPU memory lifecycle ─────────────────────────────────────────────────────


def _release_cuda_cache() -> None:
    """Return the allocator's free blocks to the driver once the models are off the GPU (#22).

    cuBLAS keeps a workspace per stream inside the caching allocator, and while it lives ``empty_cache()`` cannot
    release the segment it sits in (a few hundred MB). Clearing the workspaces first lets the whole cache go; cuBLAS
    allocates a new one on the next matmul. What stays is the CUDA context itself, which only ending the process frees.
    """
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    gc.collect()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    torch.cuda.empty_cache()


def _move_speech_tokenizer(model, target) -> None:
    """Move the codec qwen-tts attaches as ``model.speech_tokenizer`` (#22).

    It is a ``Qwen3TTSTokenizer``, a plain object wrapping its own nn.Module, loaded with the same device_map, so
    ``Module.to()`` on the TTS model never reaches it: a demote to the CPU left one codec per loaded model on the GPU.
    Its cached ``.device`` is synced too, as the tokenizer places its inputs there.
    """
    tokenizer = getattr(model, "speech_tokenizer", None)
    module = getattr(tokenizer, "model", None)
    if module is None or not callable(getattr(module, "to", None)):
        return
    module.to(target)
    tokenizer.device = getattr(module, "device", target)


# ── Weights: checkpoints and their hashes ────────────────────────────────────

# What a checkpoint directory must hold to load with Qwen3TTSModel.from_pretrained: the model config and weights,
# generation_config.json and speech_tokenizer/ (its from_pretrained reads both), and the text tokenizer the
# processor loads. The Qwen3-TTS fine-tuning scripts write such a directory: a copy of the model they started from
# with the trained weights and config.json written over it.
CHECKPOINT_REQUIRED = ("config.json", "generation_config.json", "tokenizer_config.json", "speech_tokenizer/config.json")
CHECKPOINT_WEIGHTS = ("model.safetensors", "model.safetensors.index.json")
# The model slots a checkpoint can fill, by its config.json ``tts_model_type``.
CHECKPOINT_SLOTS = ("base", "custom_voice")


class CheckpointRefused(Exception):
    """``POST /admin/load`` can't use the named checkpoint; ``status`` is the HTTP answer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _model_files(directory: Path) -> dict[str, Path]:
    """The files a load reads from a model directory: its top level and ``speech_tokenizer/`` (dotfiles skipped),
    by path relative to it."""
    files: dict[str, Path] = {}
    for sub in ("", "speech_tokenizer"):
        folder = directory / sub if sub else directory
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.name.startswith(".") or not path.is_file():
                continue
            files[f"{sub}/{path.name}" if sub else path.name] = path
    return files


def _resolve_checkpoint(name: str) -> tuple[Path, str]:
    """``(directory, slot)`` of checkpoint *name* under ``TTS_CHECKPOINT_ROOT``, checked before anything unloads.

    503 when no root is configured, 400 for a name that escapes the root (argus-cortex ``safe_join``: ``..``, an
    absolute path, a symlink out), 404 when there is no such directory, 422 when it isn't a Qwen3-TTS model
    directory of a type this engine serves (``base`` or ``custom_voice``)."""
    if not CHECKPOINT_ROOT:
        raise CheckpointRefused(503, "TTS_CHECKPOINT_ROOT is not set: this engine loads no checkpoints")
    root = Path(CHECKPOINT_ROOT)
    if not root.is_dir():
        raise CheckpointRefused(503, f"TTS_CHECKPOINT_ROOT ({CHECKPOINT_ROOT}) is not a directory")
    try:
        path = safe_join(root, name, label="checkpoint")
    except PathRefused as exc:
        raise CheckpointRefused(400, str(exc)) from None
    if not path.exists():
        raise CheckpointRefused(404, f"no checkpoint {name!r} under TTS_CHECKPOINT_ROOT")
    if not path.is_dir():
        raise CheckpointRefused(422, f"checkpoint {name!r} is not a directory")
    missing = [f for f in CHECKPOINT_REQUIRED if not (path / f).is_file()]
    if not any((path / f).is_file() for f in CHECKPOINT_WEIGHTS):
        missing.append(" or ".join(CHECKPOINT_WEIGHTS))
    if missing:
        raise CheckpointRefused(
            422, f"checkpoint {name!r} is not a Qwen3-TTS model directory: missing {', '.join(missing)}"
        )
    base = root.resolve()
    for rel, file in _model_files(path).items():
        if not file.resolve().is_relative_to(base):
            raise CheckpointRefused(400, f"checkpoint {name!r}: {rel} links outside TTS_CHECKPOINT_ROOT")
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointRefused(422, f"checkpoint {name!r}: config.json is not JSON ({exc})") from None
    if not isinstance(config, dict) or config.get("model_type") != "qwen3_tts":
        raise CheckpointRefused(422, f"checkpoint {name!r}: config.json is not a Qwen3-TTS config")
    slot = config.get("tts_model_type")
    if slot not in CHECKPOINT_SLOTS:
        raise CheckpointRefused(
            422, f"checkpoint {name!r}: tts_model_type {slot!r} is not one this engine serves (base, custom_voice)"
        )
    return path, slot


def _stock_dir(model_id: str) -> Path:
    """The local snapshot of a stock model (already downloaded by its load)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, local_files_only=True))


def _weight_files(paths: dict[str, Path]) -> list[dict]:
    """``[{name, sha256, bytes}]`` for the files a load read. Blocking: called in the load's worker thread."""
    return [
        {"name": name, "sha256": _sha256(path), "bytes": path.stat().st_size} for name, path in sorted(paths.items())
    ]


def _fingerprint(files: list[dict] | None) -> str | None:
    """One sha256 for a set of weight files, recomputable from ``/health``'s ``weights.files`` (docs/api.md, "Weights
    fingerprint"): one line ``<name>:<sha256>`` per file, ``name`` exactly as listed (slot prefix kept), the lines
    sorted byte-wise as UTF-8, each ending in ``\\n`` (the last one too), sha256 of those bytes, lowercase hex. A
    slot's fingerprint is this over the files named ``<slot>/...``. Identical to the XTTS engine's."""
    if files is None:
        return None
    lines = sorted(f"{f['name']}:{f['sha256']}\n".encode() for f in files)
    return hashlib.sha256(b"".join(lines)).hexdigest()


def _slot_fingerprint(files: list[dict] | None, slot: str) -> str | None:
    if files is None:
        return None
    return _fingerprint([f for f in files if f["name"].startswith(f"{slot}/")])


# ── Seeded generation ────────────────────────────────────────────────────────

SEED_MAX = 2**32 - 1  # numpy's legacy seed range, and every engine's contract bound


class RngBusy(Exception):
    """A generation waited ``TTS_RNG_WAIT_S`` for the sampler while a seeded one held it: answered 503."""


class _RngGate:
    """Who may draw from torch's process-wide RNG while a generation samples.

    Unseeded generations share it (they run side by side, as before seeds existed). A seeded one runs alone: it
    waits for those in flight, new ones wait for it, and it seeds at the start, so nothing else draws between its
    seed and its last sample. Blocking (threading): enter it from a generation thread (_GENERATION_POOL), never the
    event loop or the shared to_thread pool. Waiting seeded generations go first, so a stream of unseeded ones
    can't starve them. A wait longer than *timeout* raises RngBusy."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._shared = 0
        self._exclusive = False
        self._waiting = 0

    @contextlib.contextmanager
    def shared(self, timeout: float | None = None):
        with self._cond:
            if not self._cond.wait_for(lambda: not self._exclusive and not self._waiting, timeout):
                raise RngBusy(f"waited {timeout:g}s for a seeded generation to finish")
            self._shared += 1
        try:
            yield
        finally:
            with self._cond:
                self._shared -= 1
                self._cond.notify_all()

    @contextlib.contextmanager
    def exclusive(self, timeout: float | None = None):
        with self._cond:
            self._waiting += 1
            try:
                entered = self._cond.wait_for(lambda: not self._exclusive and not self._shared, timeout)
            finally:
                self._waiting -= 1
            if not entered:
                self._cond.notify_all()  # unseeded generations held back by this one may go
                raise RngBusy(f"waited {timeout:g}s for the generations in flight to finish")
            self._exclusive = True
        try:
            yield
        finally:
            with self._cond:
                self._exclusive = False
                self._cond.notify_all()


_rng_gate = _RngGate()
# Generations run here, not in the default executor: one waiting for the gate holds a thread, and a full default
# pool would stall every other to_thread call (clone prompts, WAV encoding, S3 uploads).
_GENERATION_POOL = ThreadPoolExecutor(max_workers=GENERATION_THREADS, thread_name_prefix="tts-gen")


def _rng_timeout() -> float | None:
    return RNG_WAIT_S if RNG_WAIT_S > 0 else None


async def _to_the_end(fut):
    """Await a thread's future; a caller cancelled meanwhile still waits for the thread before the cancellation goes on.

    Cancelling an await on a thread doesn't stop the thread. Under a model lease that would release the lease while
    the thread still runs on the GPU: the idle timer or /admin/evict, /admin/unload or /admin/load could then move or
    free the models under it. So the lease outlives the work, and a failure of work nobody waits for any more is
    logged rather than lost. (XTTS does the same.)"""
    fut = asyncio.ensure_future(fut)
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        while not fut.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({fut})  # cancelled again: the thread still holds the models
        if not fut.cancelled() and fut.exception() is not None:
            exc = fut.exception()
            logger.warning("tts_cancelled_work_failed", error=str(exc), exc_info=exc)
        raise


async def _thread(fn, *args):
    """asyncio.to_thread for work done under a model lease: see _to_the_end."""
    return await _to_the_end(asyncio.to_thread(fn, *args))


async def _in_generation_thread(fn, *args):
    """``fn(*args)`` on a generation thread (as asyncio.to_thread, context included, but not the shared pool).
    A cancelled caller waits for the thread (see _to_the_end): it runs under the caller's lease."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    return await _to_the_end(loop.run_in_executor(_GENERATION_POOL, functools.partial(ctx.run, fn, *args)))


def _seed_rngs(seed: int) -> None:
    """Seed every RNG generation can draw from: python's, numpy's and torch's (``manual_seed`` seeds the CPU
    generator and every CUDA device's)."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > SEED_MAX:
        raise ValueError(f"seed must be an integer in 0..{SEED_MAX}")
    random.seed(seed)
    with contextlib.suppress(ImportError):
        import numpy as np

        np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


@contextlib.contextmanager
def _sampling(seed: int | None):
    """Around one generation (in its worker thread): seeded and alone, or unseeded and shared. See _RngGate."""
    if seed is None:
        with _rng_gate.shared(_rng_timeout()):
            yield
        return
    with _rng_gate.exclusive(_rng_timeout()):
        _seed_rngs(seed)
        yield


def _seeded(render, seed: int | None):
    """``render(text)`` as ``run(text, index=0)``: each call sampled under the gate, a seeded one from
    ``seed + index``. ``/synthesise`` renders once (index 0); ``/synthesise/stream`` renders sentence *index* with
    its own seed, so it reseeds before every sentence and needn't keep the RNG between them."""

    def run(text: str, index: int = 0):
        with _sampling(None if seed is None else (seed + index) % (SEED_MAX + 1)):
            return render(text)

    return run


# ── speed: time-stretch after synthesis ───────────────────────────────────────
# Qwen has no speaking-rate control, so each rendered clip (the whole text, or one streamed sentence) is stretched.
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


def _stretched(render, speed):
    """``render(text)`` with its output time-stretched to ``speed`` (``_effective_speed``). ``render`` itself at
    1.0. The stretch runs in the caller's thread, the generation thread."""
    speed = _effective_speed(speed)
    if speed == 1.0:
        return render

    def run(text: str):
        audio_arrays, sample_rate = render(text)
        if audio_arrays is None or len(audio_arrays) == 0:
            return audio_arrays, sample_rate  # _to_pcm reports it
        import numpy as np

        audio = np.concatenate([np.asarray(a, dtype=np.float32).reshape(-1) for a in audio_arrays])
        return [_time_stretch(audio, speed, int(sample_rate))], sample_rate

    return run


def _clear_traceback_frames(exc: BaseException) -> None:
    """Drop the locals of every finished frame in ``exc``'s traceback and in those of the exceptions chained to it
    (the retry without sdpa in ``_load`` chains the first attempt's)."""
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]


class TTSModelManager:
    """Three-state lifecycle: unloaded → gpu → cpu.

    The first load uses device_map=<TTS_DEVICE>. A later idle demotes with
    .to("cpu"); the next request moves that same module back. Do not reload
    with device_map="cpu" and then .to("cuda") — Accelerate hooks survive
    that move and generation becomes ~50× real time.
    After keep_alive_gpu seconds of idle the models demote to CPU.
    After keep_alive_cpu seconds on CPU the models fully unload. That CPU stage follows
    any demotion, idle or /admin/evict: keep_alive_gpu=-1 only stops the idle demotion.

    Generation must hold a lease (``async with _mgr.use(): ...``) for as long as
    it touches the models. Demotion and unload wait until no lease is held, and
    the idle timer only starts when the last lease is released.
    """

    def __init__(self) -> None:
        self.keep_alive_gpu = KEEP_ALIVE_GPU
        self.keep_alive_cpu = KEEP_ALIVE_CPU
        self._state = ModelState.UNLOADED
        self._error: str | None = None
        self._base_model = None
        self._custom_model = None
        self._last_used: float = 0.0
        self._lock = asyncio.Lock()
        self._evict_task: asyncio.Task | None = None
        # The first load runs as its own task so a cancelled caller (client gone,
        # timeout) can't strand the state in LOADING: the task sets GPU/ERROR itself.
        self._load_task: asyncio.Task | None = None
        # Likewise a GPU<->CPU move: its task sets the new state once the weights
        # have moved, so a cancelled caller can't leave _state naming the old device.
        self._move_task: asyncio.Task | None = None
        self._in_use = 0
        self._idle = asyncio.Event()
        self._idle.set()
        # The checkpoint /admin/load selected, as (name, directory, slot), or None for the stock models. It replaces
        # the model of its slot (base or custom_voice); the other slot loads stock per TTS_LOAD_MODELS. /admin/load
        # and /admin/unload change it, and so does a load of it that fails (stock is selected again, so a broken
        # checkpoint isn't retried by every request); an idle unload keeps it, so the next load reads the same weights.
        self._checkpoint: tuple[str, Path, str] | None = None
        # [{name, sha256, bytes}] of the files the last load of the selected weights read; None until one has.
        # Computed with them: the fingerprint of all of them, and per loaded slot {checkpoint (its name if that slot
        # was loaded from it, else None), fingerprint}. Evicting to the CPU and promoting again moves the same
        # weights, so it keeps all of this; a load (re)sets it, and a failed move (which frees the models) clears it.
        self._weight_files: list[dict] | None = None
        self._weights_fingerprint: str | None = None
        self._slots: dict[str, dict] | None = None

    def _set_weights(self, files: list[dict] | None, slots: dict[str, str | None] | None = None) -> None:
        """Record what a load read (``slots``: slot -> the checkpoint name it was loaded from, or None for stock)."""
        self._weight_files = files
        self._weights_fingerprint = _fingerprint(files)
        self._slots = (
            None
            if files is None
            else {
                slot: {"checkpoint": name, "fingerprint": _slot_fingerprint(files, slot)}
                for slot, name in sorted((slots or {}).items())
            }
        )

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def weights(self) -> dict:
        """``/health``'s ``weights``: the selected checkpoint (None = stock), the files its last load hashed, their
        fingerprint, and each loaded slot's checkpoint and fingerprint (``models``)."""
        return {
            "checkpoint": self._checkpoint[0] if self._checkpoint else None,
            "fingerprint": self._weights_fingerprint,
            "files": self._weight_files,
            "models": self._slots,
        }

    def identity(self, slot: str | None) -> dict:
        """Which weights a request generates with, given the model slot it uses. Call it while holding a lease, so
        it names the weights that lease holds (``/admin/load`` is refused while any lease is held)."""
        info = (self._slots or {}).get(slot) or {}
        return {"model": slot, "checkpoint": info.get("checkpoint"), "weights_fingerprint": info.get("fingerprint")}

    @property
    def base_model(self):
        return self._base_model

    @property
    def custom_model(self):
        return self._custom_model

    @property
    def is_ready(self) -> bool:
        return self._state in (ModelState.CPU, ModelState.GPU)

    def _load(self, device: str) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16
        ids = MODEL_IDS[MODEL_SIZE]
        # Single-device map on the real target. See the class docstring.
        device_map = device if str(device).startswith("cuda") else "cpu"

        def _load_one(model_id: str, revision: str | None = None):
            # Prefer torch's built-in SDPA attention over the slow "manual PyTorch"
            # path used when flash-attn is absent. Fall back if the model rejects
            # the kwarg (custom model may not honor HF's attn dispatch).
            extra = {"revision": revision} if revision else {}
            try:
                return Qwen3TTSModel.from_pretrained(
                    model_id,
                    device_map=device_map,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    **extra,
                )
            except (TypeError, ValueError) as exc:
                logger.warning("tts_sdpa_unsupported", error=str(exc))
                return Qwen3TTSModel.from_pretrained(
                    model_id,
                    device_map=device_map,
                    dtype=dtype,
                    **extra,
                )

        # Each slot loads the selected checkpoint if it is that slot's, else the stock model if TTS_LOAD_MODELS
        # asks for it.
        checkpoint = self._checkpoint
        self._set_weights(None)  # until this load hashes what it read
        sources: dict[str, tuple[str, Path | None]] = {}  # slot -> (what to load, its directory if local)
        for slot in CHECKPOINT_SLOTS:
            if checkpoint is not None and checkpoint[2] == slot:
                sources[slot] = (os.fspath(checkpoint[1]), checkpoint[1])
            elif LOAD_MODELS in ("both", slot):
                sources[slot] = (ids[slot], None)

        def _stock_revision(slot: str, directory) -> str | None:
            if directory is not None:
                return None  # a local checkpoint directory is not a Hub id
            env = os.getenv(f"TTS_MODEL_REVISION_{MODEL_SIZE.upper()}_{slot.upper()}", "").strip()
            return env or MODEL_REVISIONS[MODEL_SIZE][slot]

        if "base" in sources:
            logger.info("loading_qwen3_tts_base", model=sources["base"][0], target=device_map)
            self._base_model = _load_one(sources["base"][0], _stock_revision("base", sources["base"][1]))
            logger.info("qwen3_tts_base_loaded", device=device_map)

        if "custom_voice" in sources:
            logger.info("loading_qwen3_tts_custom_voice", model=sources["custom_voice"][0], target=device_map)
            self._custom_model = _load_one(
                sources["custom_voice"][0], _stock_revision("custom_voice", sources["custom_voice"][1])
            )
            logger.info("qwen3_tts_custom_voice_loaded", device=device_map)

        # The files those loads read, hashed here (the load's worker thread) once per load, never per request. A
        # hash that fails fails the load (_run_load frees the models), so no model runs unreported.
        read: dict[str, Path] = {}
        for slot, (source, directory) in sources.items():
            for rel, path in _model_files(directory or _stock_dir(source)).items():
                read[f"{slot}/{rel}"] = path
        self._set_weights(
            _weight_files(read),
            {slot: checkpoint[0] if directory is not None else None for slot, (_, directory) in sources.items()},
        )

    def _move_to_device(self, device: str) -> None:
        import torch

        target = torch.device(device)
        # Qwen3TTSModel is a plain wrapper with no .to(); the real nn.Module lives
        # on `.model`. Move that, then sync the wrapper's cached `.device` so
        # generate() places inputs on the same device as the weights.
        wrapper = inner = None
        try:
            for wrapper in (self._base_model, self._custom_model):
                if wrapper is None:
                    continue
                inner = getattr(wrapper, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to(target)
                    wrapper.device = getattr(inner, "device", target)
                elif hasattr(wrapper, "to") and callable(wrapper.to):
                    wrapper.to(target)
                _move_speech_tokenizer(inner if inner is not None else wrapper, target)
        finally:
            wrapper = inner = None

        if device == "cpu":
            _release_cuda_cache()

    async def _run_load(self) -> None:
        failure: Exception | None = None
        try:
            await asyncio.to_thread(self._load, DEVICE)
        except Exception as exc:
            # The frames of a from_pretrained that failed part-way hold the model it was building, and this task keeps
            # the exception. Clear them first, or _free_models() can't return that memory.
            _clear_traceback_frames(exc)
            failure = exc
        if failure is not None:
            # _load assigns the base model before it loads custom_voice. Free what
            # it got as far as, or that copy stays on the GPU with no idle timer
            # and the retry allocates a second one beside it.
            self._free_models()
            self._state = ModelState.ERROR
            self._error = str(failure)
            if self._checkpoint is not None:
                # From /admin/load or a lazy reload after an idle unload: select stock, so the next request loads it
                # rather than retrying the broken directory. /health and every response then name stock.
                logger.error(
                    "tts_checkpoint_dropped", checkpoint=self._checkpoint[0], reason="load failed", error=str(failure)
                )
                self._error = f"checkpoint {self._checkpoint[0]}: {failure}"
                self._checkpoint = None
                self._set_weights(None)
            logger.error("tts_load_failed", error=self._error)
            try:
                raise failure.with_traceback(None)
            finally:
                failure = None
        self._state = ModelState.GPU
        self._error = None
        if self._in_use == 0 and not self._lock.locked():
            # Nobody is waiting on this load (its caller was cancelled): start
            # the idle timer so the models don't sit on the GPU forever.
            self._last_used = time.time()
            self._arm_evict()

    async def _await_load(self) -> None:
        """Wait for an in-flight load. Shielded: cancelling the waiter leaves the
        load running, and the load task still sets the final state."""
        task = self._load_task
        if task is not None and not task.done():
            await asyncio.shield(task)

    async def _move(self, device: str, state: ModelState) -> None:
        """Move the weights to ``device`` and only then set ``state``, in a task
        the caller awaits through asyncio.shield: cancelling the caller leaves
        the move (and its state update) to finish, so ``_state`` always names
        where the weights are."""

        async def run() -> None:
            failure: Exception | None = None
            try:
                try:
                    await asyncio.to_thread(self._move_to_device, device)
                except Exception as exc:
                    # Part of the weights may have moved: neither device's state is
                    # true any more, and no idle timer is armed. Clear frame locals
                    # first so exc's traceback does not pin the models while
                    # _free_models() returns their memory.
                    traceback.clear_frames(exc.__traceback__)
                    failure = exc
                if failure is not None:
                    self._free_models()
                    self._set_weights(None)  # nothing is loaded: /health must not report a fingerprint
                    self._state = ModelState.ERROR
                    self._error = str(failure)
                    logger.error("tts_move_failed", target=device, error=str(failure))
                    try:
                        raise failure.with_traceback(None)
                    finally:
                        failure = None
                self._state = state
                if self._in_use == 0 and not self._lock.locked():
                    # Its caller was cancelled and nobody else holds the lock: arm
                    # the idle timer it would have armed, so the next stage still runs.
                    self._last_used = time.time()
                    self._arm_evict()
            finally:
                if self._move_task is asyncio.current_task():
                    self._move_task = None

        self._move_task = asyncio.create_task(run())
        self._move_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        await asyncio.shield(self._move_task)

    async def _await_move(self) -> None:
        """Let an orphaned move finish (and set its state) before reading the state."""
        task = self._move_task
        if task is not None and not task.done():
            with contextlib.suppress(
                Exception
            ):  # only waiting for the orphaned task; its own handler records any failure
                await asyncio.shield(task)

    async def _make_ready(self) -> None:
        # Caller holds self._lock.
        await self._await_move()
        if self._state == ModelState.LOADING:
            await self._await_load()  # raises the load's error, if it failed

        if self._state == ModelState.GPU:
            return

        if self._state in (ModelState.UNLOADED, ModelState.ERROR):
            self._state = ModelState.LOADING
            self._load_task = asyncio.create_task(self._run_load())
            # Retrieve the exception even when no caller is left to await it.
            self._load_task.add_done_callback(lambda t: t.cancelled() or t.exception())
            await self._await_load()
            return

        if self._state == ModelState.CPU:
            if DEVICE.startswith("cuda"):
                logger.info("tts_promoting_to_gpu", device=DEVICE)
                await self._move(DEVICE, ModelState.GPU)
                logger.info("tts_on_gpu")
            else:
                self._state = ModelState.GPU  # CPU-only: treat as "ready"

    async def ensure_gpu(self) -> None:
        """Guarantee models are on GPU and reset the idle timer.

        Does not protect a following generation; use ``use()`` for that.
        """
        async with self._lock:
            await self._make_ready()
            self._last_used = time.time()
            if self._in_use == 0:
                self._arm_evict()

    @asynccontextmanager
    async def use(self) -> AsyncIterator["TTSModelManager"]:
        """Put the models on GPU and hold them there for the whole block.

        Don't call ensure_gpu/demote_to_cpu/unload inside the block: they take
        the lock a waiting demote/unload holds, which would deadlock.
        """
        await self.acquire()
        try:
            yield self
        finally:
            self.release()

    async def acquire(self) -> None:
        """Take a lease by hand (``use()`` is the usual way). Every successful
        ``acquire()`` needs exactly one ``release()``, on the event loop thread.
        ``/synthesise/stream`` uses the pair to hand its lease to the response."""
        async with self._lock:
            await self._make_ready()
            self._in_use += 1
            self._idle.clear()
            if self._evict_task and not self._evict_task.done():
                self._evict_task.cancel()

    def release(self) -> None:
        self._in_use -= 1
        self._last_used = time.time()
        if self._in_use == 0:
            self._idle.set()
            self._arm_evict()

    async def _demote_locked(self) -> None:
        await self._await_move()
        if self._state != ModelState.GPU:
            return
        if DEVICE == "cpu":
            self._state = ModelState.CPU  # nothing to move; lets the CPU stage run
            return
        logger.info("tts_demoting_to_cpu")
        await self._move("cpu", ModelState.CPU)
        logger.info("tts_on_cpu")

    async def demote_to_cpu(self) -> None:
        """Move GPU → CPU (waits for in-flight generations), then start the CPU-stage
        timer: ``keep_alive_cpu`` decides when the models leave RAM, whatever
        ``keep_alive_gpu`` is (#52)."""
        async with self._lock:
            await self._idle.wait()
            await self._await_load_quietly()
            if self._state != ModelState.GPU:
                return
            await self._demote_locked()
            if self._state == ModelState.CPU:
                self._arm_evict()

    def _free_models(self) -> None:
        """Drop both models and return their memory. Does not set the state."""
        for attr in ("_base_model", "_custom_model"):
            model = getattr(self, attr)
            if model is not None:
                del model
                setattr(self, attr, None)
        gc.collect()
        _release_cuda_cache()

    def _unload_locked(self) -> None:
        self._free_models()
        self._state = ModelState.UNLOADED
        logger.info("tts_fully_unloaded")

    async def unload(self, to_stock: bool = False) -> None:
        """Full unload (waits for in-flight generations). ``to_stock``
        (``/admin/unload``) also drops a loaded checkpoint, so the next load
        reads the stock models."""
        async with self._lock:
            await self._idle.wait()
            await self._await_load_quietly()
            if self._evict_task and not self._evict_task.done() and self._evict_task is not asyncio.current_task():
                self._evict_task.cancel()
            self._unload_locked()
            if to_stock and self._checkpoint is not None:
                logger.info("tts_checkpoint_dropped", checkpoint=self._checkpoint[0])
                self._checkpoint = None
                self._set_weights(None)

    async def load_weights(self, checkpoint: tuple[str, Path, str] | None) -> bool:
        """``/admin/load``: replace the loaded models by *checkpoint* (``(name, directory, slot)``; None = stock),
        loaded onto ``TTS_DEVICE`` now and hashed. False while a lease is held (busy): nothing changes.

        It waits for a load or move in progress, frees the old models, then loads the new ones as a shielded task
        (a cancelled caller can't strand it half-way). A load that fails frees whatever it loaded and leaves the
        stock models selected (_run_load; the state says ``error``; the next request loads stock), and raises."""
        async with self._lock:
            if self._in_use:
                logger.info("tts_load_refused_busy", in_use=self._in_use)
                return False
            await self._await_load_quietly()
            if self._evict_task and not self._evict_task.done():
                self._evict_task.cancel()
            self._unload_locked()
            self._checkpoint = checkpoint
            self._set_weights(None)
            self._state = ModelState.LOADING
            self._load_task = asyncio.create_task(self._run_load())
            self._load_task.add_done_callback(lambda t: t.cancelled() or t.exception())
            await self._await_load()
            self._last_used = time.time()
            if self._in_use == 0:
                self._arm_evict()
            return True

    async def _await_load_quietly(self) -> None:
        """Let an in-flight load finish before demoting/unloading, so the worker
        thread can't assign models after they were freed. Its failure is not ours.
        An orphaned GPU<->CPU move is waited for too."""
        with contextlib.suppress(Exception):  # only waiting for the orphaned load; its own handler records any failure
            await self._await_load()
        await self._await_move()

    def _arm_evict(self) -> None:
        if self._evict_task and not self._evict_task.done():
            self._evict_task.cancel()
        self._evict_task = asyncio.create_task(self._eviction_loop())

    async def _eviction_loop(self) -> None:
        # Armed when the models go idle; any new lease cancels it. A stage that
        # finds a lease held just stops: the lease's release re-arms the timer.
        try:
            # GPU keep-alive. Negative pins the models on GPU; it skips only this
            # step, so models evicted to the CPU still get the CPU stage (#52).
            if self._state == ModelState.GPU:
                if self.keep_alive_gpu < 0:
                    return
                if self.keep_alive_gpu > 0:
                    await asyncio.sleep(self.keep_alive_gpu)
                async with self._lock:
                    if self._state != ModelState.GPU or self._in_use:
                        return
                    await self._demote_locked()
            elif self._state != ModelState.CPU:
                return

            # CPU keep-alive (only once the models are actually on CPU)
            if self.keep_alive_cpu < 0:
                return
            if self.keep_alive_cpu > 0:
                await asyncio.sleep(self.keep_alive_cpu)
            async with self._lock:
                await self._await_move()
                if self._state != ModelState.CPU or self._in_use:
                    return
                self._unload_locked()
        except asyncio.CancelledError:
            pass
        except Exception:
            # Nothing awaits this task. A failed move has already freed the models
            # and set ERROR (see _move); log instead of dying unretrieved.
            logger.error("tts_eviction_failed", state=self._state.value, exc_info=True)


# ── Global state ─────────────────────────────────────────────────────────────

_mgr = TTSModelManager()
_s3_client = None
_clone_cache: OrderedDict = OrderedDict()
_clone_cache_lock = threading.Lock()
_clone_cache_seq = 0
_clone_invalidated_floor = 0
_clone_invalidated_at: OrderedDict[str, int] = OrderedDict()
_CLONE_TOMBSTONE_MAX = 1024


def _invalidate_clone_cache_locked(clone_key: str) -> None:
    global _clone_cache_seq, _clone_invalidated_floor
    _clone_cache_seq += 1
    _clone_cache.pop(clone_key, None)
    _clone_invalidated_at[clone_key] = _clone_cache_seq
    _clone_invalidated_at.move_to_end(clone_key)
    while len(_clone_invalidated_at) > _CLONE_TOMBSTONE_MAX:
        _, seq = _clone_invalidated_at.popitem(last=False)
        if seq > _clone_invalidated_floor:
            _clone_invalidated_floor = seq


def _require_s3_credentials() -> None:
    """Raise unless S3 is usable: both credentials, an http(s) endpoint and a bucket. Called at startup, and again
    before the first client is built for anything that skips the lifespan. An empty S3_ENDPOINT_URL used to pass
    here and fail every /synthesise after the audio was rendered (``ValueError: Invalid endpoint``, #22)."""
    if not (S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY):
        raise RuntimeError("S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY must be set; there are no defaults")
    endpoint = urlsplit(S3_ENDPOINT_URL.strip())
    if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
        raise RuntimeError(f"S3_ENDPOINT_URL must be an http(s) URL, got {S3_ENDPOINT_URL!r}")
    if not S3_BUCKET_NAME.strip():
        raise RuntimeError("S3_BUCKET_NAME must be set")
    public = urlsplit(_s3_public_url())
    if public.scheme not in ("http", "https") or not public.netloc:
        raise RuntimeError(f"S3_PUBLIC_URL must be an http(s) URL, got {S3_PUBLIC_URL!r}")


def _s3_public_url() -> str:
    """The public base of returned URLs: S3_PUBLIC_URL, or the endpoint and bucket the objects went to (path-style)
    when it is unset or empty. It used to default to http://localhost:9000/voice whatever those two were, and to
    nothing under compose, so the URLs resolved to no stored object."""
    explicit = S3_PUBLIC_URL.strip().rstrip("/")
    return explicit or f"{S3_ENDPOINT_URL.strip().rstrip('/')}/{S3_BUCKET_NAME.strip()}"


def _get_s3_client():
    global _s3_client
    if _s3_client is None:
        _require_s3_credentials()
        import boto3

        _s3_client = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT_URL,
            aws_access_key_id=S3_ACCESS_KEY_ID,
            aws_secret_access_key=S3_SECRET_ACCESS_KEY,
        )
    return _s3_client


def _upload_to_s3(data: bytes, key: str, content_type: str = "audio/wav") -> str:
    client = _get_s3_client()
    client.put_object(Bucket=S3_BUCKET_NAME, Key=key, Body=data, ContentType=content_type)
    return f"{_s3_public_url()}/{key}"


def _prompt_item_cls():
    """qwen_tts's ``VoiceClonePromptItem``: what ``create_voice_clone_prompt``
    returns (as a one-item list)."""
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

    return VoiceClonePromptItem


def _validate_prompt(loaded, cls) -> list:
    """``loaded`` must be one ``VoiceClonePromptItem`` in a list, as
    ``create_voice_clone_prompt`` makes for one reference clip."""
    import numpy as np
    import torch

    if not (isinstance(loaded, list) and len(loaded) == 1 and isinstance(loaded[0], cls)):
        raise ValueError("the clone must hold one Qwen VoiceClonePromptItem (is it another engine's clone?)")
    item = loaded[0]

    spk = item.ref_spk_embedding
    if not (
        torch.is_tensor(spk) and spk.is_floating_point() and spk.dim() == 1 and 0 < spk.numel() <= _MAX_SPK_EMBEDDING
    ):
        raise ValueError("the clone's ref_spk_embedding must be a 1-D float tensor")
    if not np.isfinite(_to_array(spk)[0]).all():
        raise ValueError("the clone's ref_spk_embedding must be finite (no NaN or infinity)")
    xvec, icl = item.x_vector_only_mode, item.icl_mode
    if not (isinstance(xvec, bool) and isinstance(icl, bool) and xvec != icl):
        raise ValueError("the clone must set exactly one of x_vector_only_mode and icl_mode")
    text = item.ref_text
    if text is not None and not (isinstance(text, str) and len(text) <= _MAX_REF_TEXT_CHARS):
        raise ValueError("the clone's ref_text must be a string")

    code = None  # x-vector mode uses only the embedding, as create_voice_clone_prompt stores it
    if icl:
        code = item.ref_code
        if not (
            torch.is_tensor(code)
            and not code.is_floating_point()
            and not code.is_complex()
            and code.dtype != torch.bool
            and code.dim() == 2
            and 0 < code.numel() <= _MAX_REF_CODE_NUMEL
        ):
            raise ValueError("an ICL clone needs its ref_code as a 2-D integer tensor")
        if code.shape[-1] != _CODEC_CODEBOOKS:
            raise ValueError(f"an ICL clone's ref_code must have {_CODEC_CODEBOOKS} codebooks")
        values = _to_array(code)[0]
        if values.min() < 0 or values.max() >= _CODEC_CODEBOOK_SIZE:
            raise ValueError(f"an ICL clone's ref_code values must be in [0, {_CODEC_CODEBOOK_SIZE})")
        if not text:
            raise ValueError("an ICL clone needs its ref_text")
        code = code.detach().cpu()
    return [
        cls(ref_code=code, ref_spk_embedding=spk.detach().cpu(), x_vector_only_mode=xvec, icl_mode=icl, ref_text=text)
    ]


class RequestRefused(ValueError):
    """The server's own refusal of a request (422): unlike any other ValueError, its text is written for the client."""


def _prompt_object(clone_key: str) -> str:
    """Where a clone's prompt is stored, for its key (its voice_clone_id, ``voice_clones/<id>/prompt.pt``)."""
    return clone_key.removesuffix("prompt.pt") + "prompt.safetensors"


class CloneNotMigratedError(RequestRefused):
    """A stored clone is still the pickle an older version wrote, which this server does not read."""

    def __init__(self, clone_id: str):
        super().__init__(
            f"Voice clone {clone_id} is stored in the old pickled format, which is no longer read. "
            "Run migrate_clones.py (docs/voice-cloning.md#migrate-stored-clones)"
        )


def _clone_stored(clone_key: str) -> bool:
    """Whether a clone is stored, migrated or not."""
    return _s3_object_exists(_prompt_object(clone_key)) or _s3_object_exists(clone_key)


def _s3_error_code(exc: Exception) -> str:
    """The S3 error code on a botocore ClientError; empty when *exc* has no response dict."""
    response = getattr(exc, "response", None)
    error = response.get("Error") if isinstance(response, dict) else None
    return str(error.get("Code", "")) if isinstance(error, dict) else ""


def _refuse_unmigrated(clone_id: str, exc: Exception) -> None:
    """Raise ``CloneNotMigratedError`` if a clone whose prompt could not be read is still an older version's pickle."""
    missing = _s3_error_code(exc) in ("404", "NoSuchKey", "NotFound")
    if missing and _s3_object_exists(clone_id):
        logger.error("clone_not_migrated", clone_id=clone_id)
        raise CloneNotMigratedError(clone_id) from exc


def _get_clone_prompt(clone_id: str):
    with _clone_cache_lock:
        if clone_id in _clone_cache:
            _clone_cache.move_to_end(clone_id)
            return _clone_cache[clone_id]
        load_seq = _clone_cache_seq

    from botocore.exceptions import ClientError

    client = _get_s3_client()
    buf = io.BytesIO()
    try:
        client.download_fileobj(S3_BUCKET_NAME, _prompt_object(clone_id), buf)
    except ClientError as exc:
        error_code = _s3_error_code(exc) or "Unknown"
        _refuse_unmigrated(clone_id, exc)
        logger.error("clone_prompt_s3_error", clone_id=clone_id, error_code=error_code)
        if error_code in ("404", "NoSuchKey", "NotFound"):
            raise RequestRefused(f"Voice clone prompt not found: {clone_id}") from exc
        raise
    try:
        prompt = _prompt_from_safetensors(buf.getvalue())
    except ValueError as exc:
        logger.error("clone_prompt_invalid", clone_id=clone_id, error=str(exc))
        raise RequestRefused(f"Voice clone is not a valid Qwen clone: {clone_id}") from exc

    with _clone_cache_lock:
        invalidated_seq = max(_clone_invalidated_floor, _clone_invalidated_at.get(clone_id, 0))
        if invalidated_seq <= load_seq:
            _clone_cache[clone_id] = prompt
            _clone_cache.move_to_end(clone_id)
            if len(_clone_cache) > _CLONE_CACHE_MAX:
                _clone_cache.popitem(last=False)

    return prompt


_CLONE_KEY_RE = re.compile(r"voice_clones/([A-Za-z0-9_-]{1,64})/prompt\.pt")


def _load_clone_for(clone_id: str, consumer: str | None):
    """A stored clone's prompt for a synthesis caller: the owner check and the load, as one step under the clone's
    write lock, so the prompt is the one whose owner was checked (cached or not). An owned clone speaks only for its
    owner; anyone else gets what a missing clone gets, so the answer doesn't say it exists. A clone with no recorded
    owner stays open to every caller (docs/api.md#clone-owners). ``consumer`` is None for a caller with no valid
    bearer. ``clone_id`` is the clone's key or its bare companion id, which means that key from here on: the owner check,
    the cache and the refusal are the same for both. Any other spelling is refused, as it would name a prompt whose
    owner wasn't looked up."""
    match = _CLONE_KEY_RE.fullmatch(clone_id)
    companion_id = match[1] if match else clone_id
    if not _COMPANION_ID_RE.fullmatch(companion_id):
        raise RequestRefused(f"Voice clone prompt not found: {clone_id}")
    clone_key = _clone_key(companion_id)
    with _clone_lock(companion_id):
        if _owned_by_another(companion_id, consumer):
            logger.warning("clone_synthesis_refused", voice_clone_id=companion_id)
            raise RequestRefused(f"Voice clone prompt not found: {clone_key}")
        return _get_clone_prompt(clone_key)


def _gpu_memory_info() -> dict | None:
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(dev) / 1024**2
            reserved = torch.cuda.memory_reserved(dev) / 1024**2
            total = torch.cuda.get_device_properties(dev).total_memory / 1024**2
            return {
                "allocated_mb": round(allocated, 1),
                "reserved_mb": round(reserved, 1),
                "total_mb": round(total, 1),
            }
    except Exception as exc:
        logger.warning("gpu_memory_info_failed", error=str(exc))
    return None


def _get_supported_languages() -> list[str]:
    """Return ISO codes for languages the model supports."""
    return sorted(set(_LANGUAGE_TO_ISO.values()) - {"auto"})


# ── App lifecycle ─────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    _require_s3_credentials()  # fail at startup, not on the first upload
    # Registers gpu-tenant.yaml with argus-iris when ARGUS_GPU_BROKER_URL is set (a no-op otherwise), renews it, and
    # signs off on the way out. It never blocks startup or fails on the broker's account.
    async with aregistered(coordinator_from_env()):
        if PRELOAD:
            await _mgr.ensure_gpu()
        yield
        await _mgr.unload()


# Routes that already take ARGUS_ADMIN_TOKEN or ARGUS_ECHO_CLONE_TOKENS keep that check.
_CALLER_EXEMPT = frozenset(
    {
        "/admin/evict",
        "/admin/unload",
        "/admin/wake",
        "/admin/load",
        "/clone-voice",
        "/clones/import",
        "/clones/{companion_id}",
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
    title="Voice Stack — Qwen3-TTS", version="1.1.0", lifespan=lifespan, dependencies=[Depends(_require_caller)]
)

# Request body caps per upload route: FastAPI parses a body (multipart spooled to
# disk) before any dependency runs, so without this a caller with no token can
# send an unlimited body before the 401. Same guard as Miso's _UploadBodyCap.
_FORM_SLACK = 1024 * 1024
_UPLOAD_BODY_CAPS = {
    "/analyze-clips": lambda: MAX_CLIPS * CLIP_MAX_BYTES + _FORM_SLACK,
    "/clone-voice": lambda: CLIP_MAX_BYTES + _FORM_SLACK,
    "/clones/import": lambda: _MAX_ARCHIVE_BYTES + _FORM_SLACK,
}


class _BodyOverCap(Exception):
    pass


class _UploadBodyCap:
    """Pure ASGI: 413 for a POST body over its route's cap (``_UPLOAD_BODY_CAPS``), 400 for a malformed Content-Length.

    A declared Content-Length over the cap is refused before the body is read; a
    chunked body is counted as it streams, so at most the cap reaches the parser."""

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
        # A start already forwarded cannot be followed by the 413's start.
        started = False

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
            nonlocal started
            if over:
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        with contextlib.suppress(_BodyOverCap):
            await self.app(scope, counted, guarded)
        if over:
            if started:
                # Raising aborts the response: the server drops the connection, and
                # the body is left unfinished. A 413 would be a second start.
                logger.warning("upload_body_too_large", path=scope.get("path"), cap_bytes=cap)
                raise _BodyOverCap("response already started")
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


# ── Request / Response models ─────────────────────────────────────────────────


class SynthesiseRequest(BaseModel):
    text: str
    voice_clone_id: str | None = None
    speaker: str | None = None
    voice_description: str | None = None
    instruction: str | None = None
    emotion: str = "neutral"
    language: str = Field(default="en")
    # Speaking rate, time-stretched after synthesis: 0.7 to 1.5, clamped (see _effective_speed).
    speed: float | None = None
    device: str | None = None  # XTTS-only ("cpu": no GPU promotion); Qwen ignores it
    # Seeds the sampler (python, numpy, torch CPU and CUDA). /synthesise seeds once; /synthesise/stream seeds
    # sentence i (from 0) with seed + i. See docs/api.md for what that does and doesn't make reproducible.
    seed: int | None = Field(default=None, ge=0, le=SEED_MAX)


# ── POST /synthesise ──────────────────────────────────────────────────────────


def _max_new_tokens_for(text: str) -> int:
    """Bound the talker's codec-token budget so a runaway sample can't generate
    minutes of audio for a short clip. The talker runs at ~12 Hz; English needs
    well under one frame per character, so 4x + a floor is generous headroom."""
    if TTS_MAX_NEW_TOKENS > 0:
        return TTS_MAX_NEW_TOKENS
    est = int(len(text or "") * 4) + 64
    return max(192, min(est, TTS_MAX_NEW_TOKENS_CEILING))


async def _generate_audio(req: SynthesiseRequest, identity: dict | None = None, consumer: str | None = None):
    """Render speech. Returns ``(float32 samples, sample_rate)`` or a JSONResponse error.

    Uses Base model if voice_clone_id is provided (voice cloning path).
    Uses CustomVoice model otherwise (predefined speaker + instruction path).
    ``identity``, when given, is filled with the model and weights that render it (see ``_generate_audio_leased``).
    ``consumer`` is the caller's ARGUS_ECHO_CLONE_TOKENS name: an owned clone needs its owner's.
    """
    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Models still loading"})

    async with _mgr.use():
        return await _generate_audio_leased(req, identity, consumer)


async def _generate_audio_leased(req: SynthesiseRequest, identity: dict | None = None, consumer: str | None = None):
    """Body of ``_generate_audio``; the caller holds a ``_mgr.use()`` lease. ``identity``, when given, is filled
    with ``_mgr.identity(slot)`` for the slot the request's path uses, read under that lease: ``/admin/load`` is
    refused while it is held, so these are the weights that generate the audio."""
    request_id = uuid.uuid4().hex[:12]  # ties a client-visible error to its log line
    render = await _plan_generation(req, request_id, consumer)
    if isinstance(render, JSONResponse):
        return render
    if identity is not None:
        identity.update(_mgr.identity(render.slot))
    return await _render(_seeded(_stretched(render, req.speed), req.seed), req.text, request_id)


async def _render(render, text: str, request_id: str):
    """Run ``render(text)`` on a generation thread: ``(float32 samples, sample_rate)`` or a JSONResponse."""
    try:
        audio_arrays, sample_rate = await _in_generation_thread(render, text)
    except Exception as exc:
        return _generation_error(exc, request_id)
    return _to_pcm(audio_arrays, sample_rate, request_id, text)


def _generation_error(exc: Exception, request_id: str) -> JSONResponse:
    """The client's answer to a failed generation (or clone-prompt load)."""
    if isinstance(exc, RngBusy):
        logger.warning("tts_rng_busy", request_id=request_id, reason=str(exc))
        return JSONResponse(
            status_code=503,
            content={"error": "busy: sampler in use", "request_id": request_id},
            headers={"Retry-After": "5"},
        )
    # torch.cuda.OutOfMemoryError is a RuntimeError saying "CUDA out of memory". Any other CUDA error (a device-side
    # assert, an illegal access) is not transient: it goes to the 500 below, not a retryable 503.
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        gpu_info = _gpu_memory_info()
        logger.error("tts_gpu_oom", request_id=request_id, error=str(exc), gpu=gpu_info)
        return JSONResponse(status_code=503, content={"error": "GPU OOM", "request_id": request_id, "gpu": gpu_info})
    if isinstance(exc, RequestRefused):
        logger.warning("tts_request_refused", request_id=request_id, error=str(exc))
        return JSONResponse(status_code=422, content={"error": str(exc), "request_id": request_id})
    if isinstance(exc, ValueError):
        # A library's ValueError (decoding, tensors) may name paths or internals, like the 500 below.
        logger.warning("tts_validation_error", request_id=request_id, error=str(exc), exc_info=True)
        return JSONResponse(status_code=422, content={"error": "Invalid TTS request", "request_id": request_id})
    # The exception text can name paths, devices and other internals: it goes
    # to the log, and the client gets the id to find it by.
    logger.error("tts_generation_failed", request_id=request_id, error=str(exc), exc_info=True)
    return JSONResponse(status_code=500, content={"error": "TTS generation failed", "request_id": request_id})


def _to_pcm(audio_arrays, sample_rate, request_id: str, text: str):
    """One contiguous little-endian float32 array from the model's output, or a JSONResponse."""
    if audio_arrays is None or len(audio_arrays) == 0:
        logger.error("tts_empty_output", request_id=request_id, text_chars=len(text or ""))
        return JSONResponse(status_code=500, content={"error": "TTS produced no audio", "request_id": request_id})

    import numpy as np

    audio = np.concatenate(audio_arrays) if len(audio_arrays) > 1 else audio_arrays[0]
    audio = np.ascontiguousarray(np.asarray(audio), dtype="<f4").reshape(-1)
    return audio, int(sample_rate)


def _instruct_ignored(custom) -> bool:
    """Whether this CustomVoice model drops ``instruct``: qwen-tts does for the 0.6B one (``tts_model_size`` "0b6").
    Read from the loaded model, so a 1.7B custom_voice checkpoint counts as 1.7B; TTS_MODEL_SIZE otherwise."""
    size = getattr(getattr(custom, "model", None), "tts_model_size", None)
    if isinstance(size, str):
        return size == "0b6"  # what qwen-tts tests (generate_custom_voice), without its substring match
    return MODEL_SIZE == "0.6b"


async def _plan_generation(req: SynthesiseRequest, request_id: str, consumer: str | None = None):
    """Validate ``req`` and choose its model, before any audio is rendered.

    Returns ``render(text) -> (audio_arrays, sample_rate)``, a blocking call that
    speaks ``text`` in the request's voice, or a JSONResponse for a request that
    can't be served. A clone's prompt is loaded here, so a bad ``voice_clone_id``
    is an error before ``/synthesise/stream`` sends its 200, and so is another consumer's clone (``consumer`` is the
    caller's ARGUS_ECHO_CLONE_TOKENS name, None without one). The caller holds a lease.

    Uses the Base model for a ``voice_clone_id`` (voice cloning) and the
    CustomVoice model otherwise (built-in speaker + instruction; a ``voice_description`` steers a speaker the
    same way, and needs the 1.7B model, as the 0.6B one ignores instructions).
    """
    instruction = req.instruction
    if instruction is None:
        instruction = EMOTION_TO_INSTRUCTION.get(req.emotion, "")

    language = ISO_TO_LANGUAGE.get(req.language.lower(), req.language.lower())
    if language not in ISO_TO_LANGUAGE.values():
        return JSONResponse(
            status_code=422,
            content={
                "error": f"Unsupported language: {req.language!r}. Supported: {sorted(set(ISO_TO_LANGUAGE.values()))}"
            },
        )

    if req.voice_clone_id:
        base = _mgr.base_model
        if base is None:
            return JSONResponse(
                status_code=503, content={"error": "Base model not loaded (TTS_LOAD_MODELS=custom_voice)"}
            )
        try:
            clone_prompt = await _thread(_load_clone_for, req.voice_clone_id, consumer)
        except Exception as exc:
            return _generation_error(exc, request_id)

        def render(text: str):
            return base.generate_voice_clone(
                text,
                voice_clone_prompt=clone_prompt,
                language=language,
                max_new_tokens=_max_new_tokens_for(text),
            )

        render.slot = "base"
        return render

    if req.voice_description:
        # A "designed voice" is a built-in CustomVoice speaker steered by the description as its instruction
        # (#31). qwen-tts's generate_voice_design needs a separate VoiceDesign model (1.7B only), which echo doesn't
        # load; the Base model refuses it.
        design_instruct = req.voice_description
        if instruction:
            design_instruct = f"{req.voice_description}. {instruction}"

        custom = _mgr.custom_model
        if custom is None:
            return JSONResponse(
                status_code=503,
                content={"error": "voice_description needs the CustomVoice model (TTS_LOAD_MODELS=base)"},
            )
        if _instruct_ignored(custom):
            return JSONResponse(
                status_code=422,
                content={
                    "error": "voice_description needs the 1.7b CustomVoice model: the 0.6b one ignores "
                    "instructions (TTS_MODEL_SIZE=1.7b, or a 1.7b custom_voice checkpoint)"
                },
            )
        fallback_speaker = (req.speaker or "").strip() or DEFAULT_SPEAKER
        if not fallback_speaker:
            try:
                available = sorted(custom.get_supported_speakers() or [])
            except Exception as exc:
                return _generation_error(exc, request_id)
            if not available:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "voice_description needs a speaker to steer, and the CustomVoice model lists no speaker"
                    },
                )
            fallback_speaker = available[0]
        logger.info("voice_design_speaker", speaker=fallback_speaker)

        def render(text: str):
            return custom.generate_custom_voice(
                text=text,
                speaker=fallback_speaker,
                instruct=design_instruct,
                language=language,
                max_new_tokens=_max_new_tokens_for(text),
            )

        render.slot = "custom_voice"
        return render

    custom = _mgr.custom_model
    if custom is None:
        return JSONResponse(status_code=503, content={"error": "CustomVoice model not loaded (TTS_LOAD_MODELS=base)"})
    speaker = (req.speaker or "").strip() or DEFAULT_SPEAKER
    if not speaker:
        try:
            available = sorted(custom.get_supported_speakers() or [])
        except Exception as exc:
            return _generation_error(exc, request_id)
        return JSONResponse(
            status_code=422,
            content={
                "error": "Either 'speaker', 'voice_description', or 'voice_clone_id' is required.",
                "available_speakers": available,
            },
        )

    def render(text: str):
        generate_kwargs: dict = {
            "text": text,
            "speaker": speaker,
            "language": language,
            "max_new_tokens": _max_new_tokens_for(text),
        }
        if instruction:
            generate_kwargs["instruct"] = instruction
        return custom.generate_custom_voice(**generate_kwargs)

    render.slot = "custom_voice"
    return render


def _encode_wav(audio, sample_rate: int) -> tuple[bytes, float]:
    """``(wav_bytes, duration_s)`` for ``audio``. Blocking file I/O: run it in a thread."""
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
    try:
        sf.write(tmp_path, audio, sample_rate)
        with open(tmp_path, "rb") as f:
            wav_bytes = f.read()
        return wav_bytes, sf.info(tmp_path).duration
    finally:
        os.unlink(tmp_path)


@app.post("/synthesise")
async def synthesise(req: SynthesiseRequest, request: Request = None):
    """Generate speech from text and store a WAV. Returns ``{audio_url, duration, ...}``, with the model slot and
    the weights (checkpoint, fingerprint) that rendered it."""
    t_req = time.monotonic()
    identity: dict = {}
    consumer = _bearer_consumer(request.headers.get("authorization") if request is not None else None)
    rendered = await _generate_audio(req, identity, consumer)
    if isinstance(rendered, JSONResponse):
        return rendered
    audio, sample_rate = rendered

    wav_bytes, duration = await asyncio.to_thread(_encode_wav, audio, sample_rate)

    job_id = str(uuid.uuid4())
    s3_key = f"generated/voice/{job_id}.wav"
    audio_url = await asyncio.to_thread(_upload_to_s3, wav_bytes, s3_key)

    logger.info(
        "tts_synthesised",
        job_id=job_id,
        duration=round(duration, 2),
        language=req.language,
        total_s=round(time.monotonic() - t_req, 2),
        rtf=round((time.monotonic() - t_req) / duration, 1) if duration else None,
    )

    return {
        "audio_url": audio_url,
        "duration": duration,
        "duration_seconds": round(duration, 3),
        "format": "wav",
        "seed": req.seed,
        "model": identity.get("model"),
        "checkpoint": identity.get("checkpoint"),
        "weights_fingerprint": identity.get("weights_fingerprint"),
        "engine": _ENGINE,
        "clone": req.voice_clone_id or None,
        "renderer": "local",
    }


# A sentence ends at . ! ? or … (with any closing quotes or brackets) followed by
# whitespace, at CJK full-width end punctuation, or at a blank line.
_SENTENCE_BREAK = re.compile(r"([.!?…]+[\"'”’»)\]]*\s+|[。！？]+[\"”’」』）]*\s*|\n\s*\n)")
_CJK_END = ("。", "！", "？", "」", "』", "）")
# Fragments shorter than this join the next sentence: "Dr." or "Hi!" alone would
# be rendered with odd prosody, and a model call per word costs more than it saves.
_STREAM_MIN_CHARS = 24


def _split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences for ``/synthesise/stream``, merging short ones."""
    parts = _SENTENCE_BREAK.split(text or "")
    pieces = []
    for i in range(0, len(parts), 2):
        piece = (parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")).strip()
        if piece:
            pieces.append(piece)

    def join(a: str, b: str) -> str:
        return a + b if a.endswith(_CJK_END) else f"{a} {b}"

    sentences: list[str] = []
    for piece in pieces:
        if sentences and len(sentences[-1]) < _STREAM_MIN_CHARS:
            sentences[-1] = join(sentences[-1], piece)
        else:
            sentences.append(piece)
    if len(sentences) > 1 and len(sentences[-1]) < _STREAM_MIN_CHARS:
        tail = sentences.pop()
        sentences[-1] = join(sentences[-1], tail)
    return sentences or [text]


class StreamAborted(RuntimeError):
    """A /synthesise/stream body that ended before the utterance was complete."""


class _SentenceStream:
    """The body of one ``/synthesise/stream`` response: the first sentence's PCM
    (already rendered), then each following sentence as soon as it is rendered.

    Owns the request's model lease from the moment the response is built, and
    gives it back exactly once in ``close()``. A sentence still rendering in its
    worker thread keeps the lease until it finishes, so the idle timer can't move
    the weights under it. After ``client_gone()`` or ``close()`` no new sentence starts.
    """

    def __init__(self, render, sentences: list[str], first, sample_rate: int, request_id: str):
        self._render = render
        self._rest = sentences[1:]
        self._first = first
        self.sample_rate = sample_rate
        self._request_id = request_id
        self._inflight: asyncio.Future | None = None
        self._stop = False
        self._closed = False

    def client_gone(self) -> None:
        if not self._stop:
            logger.info("tts_stream_client_gone", request_id=self._request_id)
        self._stop = True

    def close(self) -> None:
        """Give the lease back (once). Called however the response ends."""
        self._stop = True
        if self._closed:
            return
        self._closed = True
        fut = self._inflight
        if fut is not None and not fut.done():

            def _release(f: asyncio.Future) -> None:
                if not f.cancelled():
                    f.exception()  # retrieved: the stream has already ended
                _mgr.release()

            fut.add_done_callback(_release)
        else:
            _mgr.release()

    async def chunks(self):
        try:
            first, self._first = self._first, None
            yield first.tobytes()
            for i, text in enumerate(self._rest, start=2):
                if self._stop:
                    return
                # Sentence i (from 0) is index i - 1: _seeded reseeds it with seed + index.
                self._inflight = asyncio.ensure_future(_in_generation_thread(self._render, text, i - 1))
                try:
                    # Shielded: a cancelled response leaves the render to finish,
                    # and close() releases the lease when it does.
                    audio_arrays, sample_rate = await asyncio.shield(self._inflight)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # The 200 is already out, so the status can't change. Raising aborts the response: the
                    # connection closes without the chunked body's terminator, and the client sees an incomplete
                    # response, not a clean end of truncated audio (as on Miso and XTTS).
                    logger.error(
                        "tts_stream_failed", request_id=self._request_id, sentence=i, error=str(exc), exc_info=True
                    )
                    raise StreamAborted(f"sentence {i} failed: {exc}") from exc
                self._inflight = None
                pcm = _to_pcm(audio_arrays, sample_rate, self._request_id, text)
                if isinstance(pcm, JSONResponse):
                    raise StreamAborted(f"sentence {i} gave no audio")  # _to_pcm logged why
                audio, rate = pcm
                if rate != self.sample_rate:
                    logger.error(
                        "tts_stream_rate_changed", request_id=self._request_id, rate=rate, expected=self.sample_rate
                    )
                    raise StreamAborted(f"sentence {i} came at {rate} Hz, the stream is {self.sample_rate} Hz")
                yield audio.tobytes()
        finally:
            self.close()


class _PCMStreamResponse(StreamingResponse):
    """Streams a ``_SentenceStream`` and releases its lease however the response
    ends (finished, failed or cancelled).

    Races the stream against the client's ``http.disconnect`` whatever the ASGI
    spec version (Starlette only listens for it below 2.4; at 2.4 it notices on
    the next send, after one more sentence has been rendered). On disconnect
    the response ends at once and no further sentence starts; one that is
    already rendering finishes in its thread and then gives the lease back."""

    def __init__(self, stream: _SentenceStream, **kwargs):
        super().__init__(stream.chunks(), **kwargs)
        self._stream = stream

    async def __call__(self, scope, receive, send) -> None:
        async def watch() -> None:
            while (await receive()).get("type") != "http.disconnect":
                pass
            self._stream.client_gone()

        streamer = asyncio.ensure_future(self.stream_response(send))
        watcher = asyncio.ensure_future(watch())
        try:
            await asyncio.wait({streamer, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if streamer.done():
                try:
                    streamer.result()
                except OSError as exc:
                    raise ClientDisconnect() from exc
        finally:
            for task in (streamer, watcher):
                task.cancel()
            with contextlib.suppress(BaseException):  # only reaping the cancelled tasks
                await asyncio.gather(streamer, watcher, return_exceptions=True)
            self._stream.close()


@app.post("/synthesise/stream")
async def synthesise_stream(req: SynthesiseRequest, request: Request = None):
    """Stream the utterance as raw mono float32 PCM, one sentence at a time.

    The text is split into sentences, and each sentence's PCM is sent as soon as
    it is rendered. The first sentence is rendered before the ``200``, so every
    error up to and including it (validation, loading, out of memory) is a JSON
    error. A later failure aborts the response, as Miso's and XTTS's do: the
    connection closes without the chunked body's terminator, so a client sees an
    incomplete response, never a clean end of truncated audio. Argus-mask ``POST
    /speak`` reads ``X-Sample-Rate``, ``X-Audio-Format`` and ``X-Channels`` and
    then the body. One model lease covers the whole stream.
    """
    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Models still loading"})

    request_id = uuid.uuid4().hex[:12]
    await _mgr.acquire()
    handed_off = False
    try:
        consumer = _bearer_consumer(request.headers.get("authorization") if request is not None else None)
        render = await _plan_generation(req, request_id, consumer)
        if isinstance(render, JSONResponse):
            return render
        # The weights this lease holds, for the slot this path uses: /admin/load is 409 until the stream ends.
        identity = _mgr.identity(render.slot)
        render = _seeded(_stretched(render, req.speed), req.seed)
        sentences = _split_sentences(req.text)
        first = await _render(render, sentences[0], request_id)
        if isinstance(first, JSONResponse):
            return first
        audio, sample_rate = first
        stream = _SentenceStream(render, sentences, audio, sample_rate, request_id)
        response = _PCMStreamResponse(
            stream,
            media_type="application/octet-stream",
            headers={
                "X-Sample-Rate": str(sample_rate),
                "X-Audio-Format": "pcm_f32le",
                "X-Channels": "1",
                "X-Echo-Watermark": "none",
                "Connection": "close",
                "X-Echo-Model": quote(identity["model"] or ""),
                "X-Echo-Checkpoint": quote(identity["checkpoint"] or ""),  # percent-encoded; empty for stock
                "X-Echo-Weights": identity["weights_fingerprint"] or "",
                "X-Echo-Engine": _ENGINE,
                "X-Echo-Clone": quote(req.voice_clone_id or ""),
                "X-Echo-Renderer": "local",
            },
        )
        logger.info("tts_stream_started", request_id=request_id, sentences=len(sentences), language=req.language)
        handed_off = True
        return response
    finally:
        if not handed_off:
            _mgr.release()


# ── POST /clone-voice ─────────────────────────────────────────────────────────


def _clone_key(companion_id: str) -> str:
    """A companion's ``voice_clone_id``; ``companion_id`` must be validated. Its prompt is at ``_prompt_object`` of it."""
    return f"voice_clones/{companion_id}/prompt.pt"


def _s3_object_exists(key: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        _get_s3_client().head_object(Bucket=S3_BUCKET_NAME, Key=key)
    except ClientError as exc:
        code = _s3_error_code(exc)
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise
    return True


# One lock per companion_id spans the existence check through the upload, so two
# concurrent replace=false clones of the same id can't both pass the check. The
# sidecar runs a single uvicorn worker, so an in-process lock is enough.
_clone_locks: "weakref.WeakValueDictionary[str, threading.Lock]" = weakref.WeakValueDictionary()
_clone_locks_guard = threading.Lock()
_clone_voice_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()


def _clone_lock(companion_id: str) -> threading.Lock:
    with _clone_locks_guard:
        lock = _clone_locks.get(companion_id)
        if lock is None:
            lock = threading.Lock()
            _clone_locks[companion_id] = lock
        return lock


def _clone_voice_lock(companion_id: str) -> asyncio.Lock:
    lock = _clone_voice_locks.get(companion_id)
    if lock is None:
        lock = asyncio.Lock()
        _clone_voice_locks[companion_id] = lock
    return lock


def _owned_by_another(companion_id: str, consumer: str | None) -> bool:
    """Whether the clone stored under ``companion_id`` records an owner other than ``consumer``. An owned clone
    answers 404 to every other caller on download, replace and delete (docs/api.md#clone-owners). A clone with no
    recorded owner (made before owners were recorded, or under ARGUS_ECHO_CLONE_INSECURE) is open to every consumer, as is
    one with no meta.json. A corrupt one fails closed by raising ``RuntimeError`` (a 500, as on XTTS). Hold ``_clone_lock(companion_id)``, so the answer still holds when
    the caller acts on it."""
    from botocore.exceptions import ClientError

    buf = _CappedBuffer(_MAX_META_BYTES, "meta.json")
    try:
        _get_s3_client().download_fileobj(S3_BUCKET_NAME, f"voice_clones/{companion_id}/meta.json", buf)
    except ClientError as exc:
        if _s3_error_code(exc) in ("404", "NoSuchKey", "NotFound"):
            return False
        raise  # S3 failing is not "no owner": the route answers 500
    except ValueError as exc:
        raise RuntimeError(f"corrupt clone metadata for {companion_id}") from exc
    try:
        meta = json.loads(buf.getvalue().decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"corrupt clone metadata for {companion_id}") from exc
    if not isinstance(meta, dict):
        raise RuntimeError(f"clone metadata for {companion_id} must be a JSON object")
    owner = meta.get("owner")
    return owner is not None and owner != consumer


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


def _bearer_consumer(header: str | None) -> str | None:
    """The ARGUS_ECHO_CLONE_TOKENS consumer whose token ``header`` carries, or None (no token, a wrong one, none configured).
    Every token is compared, so the time taken doesn't say which one matched."""
    consumer = None
    for name, token in _clone_tokens():
        if check_bearer(header, token) and consumer is None:
            consumer = name
    return consumer


@app.post("/clone-voice", dependencies=[Depends(_clone_consumer)])
async def clone_voice(
    audio: UploadFile = File(...),
    reference_text: str = Form(""),
    companion_id: str = Form(...),
    replace: bool = Form(False),
    voice_name: str = Form(""),
    consent_id: str = Form(""),
    consumer: str | None = Depends(_clone_consumer),
):
    """Extract voice clone prompt from reference audio and store in S3.

    ``companion_id`` must match ``^[A-Za-z0-9_-]{1,64}$`` (422 otherwise). An
    existing clone is only overwritten when ``replace`` is true (409 otherwise), and never when another consumer
    owns it (404, whatever ``replace`` says).
    The clip is read through argus-cortex's ``read_upload``: over
    ``TTS_CLIP_MAX_BYTES`` is a 413. It is decoded before the model is touched
    (``_decode_clip``): not WAV or FLAC, or unreadable, is a 400; longer than
    ``TTS_CLIP_MAX_SECONDS`` a 413. Writes ``prompt.safetensors`` and a ``meta.json``.
    """
    consent_id, consent_error = _consent_from_form(consent_id)
    if consent_error:
        return JSONResponse(status_code=422, content={"error": consent_error})
    if not _COMPANION_ID_RE.fullmatch(companion_id):
        return JSONResponse(status_code=422, content={"error": _COMPANION_ID_ERROR})
    s3_key = _clone_key(companion_id)

    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Models still loading"})

    try:
        audio_bytes = await read_upload(audio, CLIP_MAX_BYTES, what=audio.filename or "audio clip")
        clip = await asyncio.to_thread(_decode_clip, audio_bytes)
    except (TooLarge, BadInput) as exc:
        return _upload_refused(exc)
    del audio_bytes

    def _check_before_lease() -> str | None:
        with _clone_lock(companion_id):
            if _owned_by_another(companion_id, consumer):
                return "owned"
            if not replace and _clone_stored(s3_key):
                return "exists"
            return None

    async with _clone_voice_lock(companion_id):
        refusal = await asyncio.to_thread(_check_before_lease)
        if refusal == "owned":
            return JSONResponse(status_code=404, content={"error": f"Voice clone not found: {companion_id}"})
        if refusal == "exists":
            return JSONResponse(
                status_code=409,
                content={"error": f"Voice clone {companion_id!r} already exists; send replace=true to overwrite"},
            )

        async with _mgr.use():
            return await _clone_voice_leased(
                clip,
                reference_text,
                companion_id,
                s3_key,
                voice_name=voice_name,
                owner=consumer,
                consent_id=consent_id,
                replace=replace,
            )


def _upload_refused(exc: ValueError) -> JSONResponse:
    """413 for an upload over its cap, 400 for a malformed one (argus-cortex limits)."""
    return JSONResponse(status_code=413 if isinstance(exc, TooLarge) else 400, content={"error": str(exc)})


async def _clone_voice_leased(
    clip,
    reference_text: str,
    companion_id: str,
    s3_key: str,
    voice_name: str = "",
    owner: str | None = None,
    consent_id: str | None = None,
    replace: bool = False,
):
    """Body of ``clone_voice``; the caller holds a ``_mgr.use()`` lease. ``clip`` is ``_decode_clip``'s
    ``(mono float32 samples, sample_rate)``."""
    if _mgr.base_model is None:
        return JSONResponse(status_code=503, content={"error": "Base model not loaded (TTS_LOAD_MODELS=custom_voice)"})

    wav, sr = clip
    duration = len(wav) / sr
    if duration < 3.0:
        return JSONResponse(status_code=422, content={"error": "Reference audio must be at least 3 seconds long"})

    try:
        use_xvector_only = not bool(reference_text)
        clone_prompt = await _thread(
            functools.partial(
                _mgr.base_model.create_voice_clone_prompt,
                (wav, sr),
                ref_text=reference_text if reference_text else None,
                x_vector_only_mode=use_xvector_only,
            )
        )
    except RuntimeError as exc:
        err_str = str(exc).lower()
        if "out of memory" in err_str:
            gpu_info = _gpu_memory_info()
            logger.error("tts_clone_gpu_oom", error=str(exc), gpu=gpu_info)
            return JSONResponse(status_code=503, content={"error": "GPU OOM", "gpu": gpu_info})
        raise

    prompt_bytes = _prompt_to_safetensors(clone_prompt)

    meta = {
        "voice_clone_id": s3_key,
        "companion_id": companion_id,
        "name": voice_name or companion_id,
        "num_clips": 1,
        "total_seconds": round(duration, 2),
        "has_transcript": bool(reference_text),
        "engine": _ENGINE,
        "owner": owner,
        "consent_id": consent_id,
        "created_at": time.time(),
    }

    def _store_checked() -> str | None:
        with _clone_lock(companion_id):
            if _owned_by_another(companion_id, owner):
                return "owned"
            if not replace and _clone_stored(s3_key):
                return "exists"
            _store_clone_objects(companion_id, s3_key, prompt_bytes, meta, clone_prompt)
            return None

    refusal = await asyncio.to_thread(_store_checked)
    if refusal == "owned":
        return JSONResponse(status_code=404, content={"error": f"Voice clone not found: {companion_id}"})
    if refusal == "exists":
        return JSONResponse(
            status_code=409,
            content={"error": f"Voice clone {companion_id!r} already exists; send replace=true to overwrite"},
        )

    logger.info("voice_cloned", companion_id=companion_id, duration=duration, s3_key=s3_key)
    return {**meta, "duration": duration}


def _meta_key(companion_id: str) -> str:
    return f"voice_clones/{companion_id}/meta.json"


def _put_meta(companion_id: str, meta: dict) -> None:
    _upload_to_s3(json.dumps(meta).encode("utf-8"), _meta_key(companion_id), "application/json")


def _read_s3_bytes(key: str) -> bytes | None:
    """Raw bytes of an S3 object, or None when it does not exist."""
    from botocore.exceptions import ClientError

    buf = io.BytesIO()
    try:
        _get_s3_client().download_fileobj(S3_BUCKET_NAME, key, buf)
    except ClientError as exc:
        code = _s3_error_code(exc)
        if code in ("404", "NoSuchKey", "NotFound"):
            return None
        raise
    return buf.getvalue()


class CloneRollbackError(RuntimeError):
    """S3 rollback failed after a clone write error, leaving stored clone objects potentially inconsistent."""


def _rollback_s3_object(companion_id: str, key: str, prev_bytes: bytes | None, content_type: str, event: str) -> None:
    """Restore *key* to *prev_bytes*, or delete it when there were none. A PUT that timed out may still
    have committed, so a failed upload is rolled back whether or not the client saw 200.

    Retries once on transient S3 errors; raises ``CloneRollbackError`` if rollback still fails.
    """
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            if prev_bytes is not None:
                _upload_to_s3(prev_bytes, key, content_type)
                return
            resp = _get_s3_client().delete_objects(Bucket=S3_BUCKET_NAME, Delete={"Objects": [{"Key": key}]}) or {}
            errors = resp.get("Errors")
            if not errors:
                return
            last_err = RuntimeError(f"S3 refused rollback delete for {key}: {errors}")
        except Exception as rollback_exc:
            last_err = rollback_exc
        if attempt == 0:
            logger.warning(f"{event}_retry", companion_id=companion_id, key=key, error=str(last_err))
    logger.error(event, companion_id=companion_id, key=key, error=str(last_err))
    raise CloneRollbackError(f"{event} ({key}): {last_err}") from last_err


def _rollback_meta(companion_id: str, meta_key: str, prev_meta: bytes | None) -> None:
    """Restore ``meta.json`` to *prev_meta*, or delete it when there was none. A PUT that timed out may still
    have committed, so a failed ``_put_meta`` is rolled back the same way as a failed prompt."""
    _rollback_s3_object(companion_id, meta_key, prev_meta, "application/json", "clone_meta_rollback_failed")


def _store_clone_objects(companion_id: str, s3_key: str, prompt_bytes: bytes, meta: dict, clone_prompt) -> None:
    """Write ``meta.json`` and ``prompt.safetensors`` and update ``_clone_cache``. Hold ``_clone_lock(companion_id)``.

    ``meta.json`` is uploaded before the prompt, which is the commit point (``GET /clones`` and
    existence checks key on it). If ``meta.json`` fails, it is restored to its previous bytes (or
    deleted when there were none): the PUT may have committed before the error. The prompt and
    ``_clone_cache`` stay as they were. If the prompt fails, both the prompt and ``meta.json`` are
    restored the same way (in case the prompt PUT committed before raising) and ``_clone_cache`` is
    evicted so it cannot hold a stale prompt.
    """
    meta_key = _meta_key(companion_id)
    prompt_key = _prompt_object(s3_key)
    prev_meta = _read_s3_bytes(meta_key)
    prev_prompt = _read_s3_bytes(prompt_key)

    try:
        _put_meta(companion_id, meta)
    except Exception as exc:
        try:
            _rollback_meta(companion_id, meta_key, prev_meta)
        except CloneRollbackError as rb_exc:
            raise CloneRollbackError(f"{exc}; rollback failed: {rb_exc}") from exc
        raise
    try:
        _upload_to_s3(prompt_bytes, prompt_key, "application/octet-stream")
    except Exception as exc:
        with _clone_cache_lock:
            _invalidate_clone_cache_locked(s3_key)
        rb_errors: list[str] = []
        for rb_step in (
            functools.partial(
                _rollback_s3_object,
                companion_id,
                prompt_key,
                prev_prompt,
                "application/octet-stream",
                "clone_prompt_rollback_failed",
            ),
            functools.partial(_rollback_meta, companion_id, meta_key, prev_meta),
        ):
            try:
                rb_step()
            except CloneRollbackError as rb_exc:
                rb_errors.append(str(rb_exc))
        if rb_errors:
            raise CloneRollbackError(f"{exc}; rollback failed: {'; '.join(rb_errors)}") from exc
        raise

    with _clone_cache_lock:
        _invalidate_clone_cache_locked(s3_key)
        _clone_cache[s3_key] = clone_prompt
        _clone_cache.move_to_end(s3_key)
        if len(_clone_cache) > _CLONE_CACHE_MAX:
            _clone_cache.popitem(last=False)


def _default_meta(companion_id: str, created_at: float | None = None) -> dict:
    """What ``GET /clones`` reports for a clone stored without a ``meta.json``
    (every clone made before Qwen wrote one)."""
    return {
        "voice_clone_id": _clone_key(companion_id),
        "companion_id": companion_id,
        "name": companion_id,
        "num_clips": 1,
        "total_seconds": None,
        "engine": _ENGINE,
        "created_at": created_at,
    }


class _CappedBuffer(io.BytesIO):
    """A download target that refuses to hold more than ``limit`` bytes.

    The write that would pass the limit raises, which ends the transfer: an oversized object is not read into memory
    first and measured afterwards. Every write is checked against where it lands, so a multipart download that
    writes its parts out of order (seek, then write) is bounded too; the position after the last write says nothing
    about the object's size."""

    def __init__(self, limit: int, what: str) -> None:
        super().__init__()
        self._limit = limit
        self._what = what

    def write(self, data) -> int:
        if self.tell() + len(data) > self._limit:
            raise ValueError(f"{self._what} is unexpectedly large")
        return super().write(data)


def _read_meta(client, companion_id: str) -> dict | None:
    """A clone's ``meta.json`` as a dict, or None if it is missing or unreadable."""
    from botocore.exceptions import ClientError

    key = _meta_key(companion_id)
    buf = _CappedBuffer(_MAX_META_BYTES, "meta.json")
    try:
        client.download_fileobj(S3_BUCKET_NAME, key, buf)
        meta = json.loads(buf.getvalue().decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("meta.json is not an object")
    except (ClientError, ValueError) as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        logger.warning("clone_meta_unreadable", key=key, error=str(exc))
        return None
    return meta


# ── GET /clones ───────────────────────────────────────────────────────────────

# GET /clones takes no token, so the consumer that owns a clone is not listed with it: its id is the lookup key
# for the gated download, delete, replace and synthesis routes.
_UNLISTED_META_FIELDS = frozenset({"owner"})


def _list_clones() -> list[dict]:
    """Every stored clone, newest first.

    A clone is a ``voice_clones/<id>/prompt.safetensors`` (or ``prompt.pt``, not yet migrated); its
    ``meta.json`` supplies the listing entry when there is one. Clones made before Qwen wrote a
    ``meta.json`` are listed from the prompt alone, with its upload time."""
    client = _get_s3_client()
    prompts: dict[str, float | None] = {}
    with_meta: set[str] = set()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix="voice_clones/"):
        for obj in page.get("Contents", []):
            parts = obj["Key"].split("/")
            if len(parts) != 3 or not _COMPANION_ID_RE.fullmatch(parts[1]):
                continue
            if parts[2] in ("prompt.safetensors", "prompt.pt"):
                modified = obj.get("LastModified")
                prompts[parts[1]] = modified.timestamp() if hasattr(modified, "timestamp") else None
            elif parts[2] == "meta.json":
                with_meta.add(parts[1])

    clones: list[dict] = []
    for companion_id, modified in prompts.items():
        meta = _read_meta(client, companion_id) if companion_id in with_meta else None
        if meta is None:
            meta = _default_meta(companion_id, modified)
        else:
            meta.setdefault("voice_clone_id", _clone_key(companion_id))
            meta.setdefault("companion_id", companion_id)
            meta.setdefault("engine", _ENGINE)
        clones.append({k: v for k, v in meta.items() if k not in _UNLISTED_META_FIELDS})

    def _created(c: dict) -> float:
        # One type for the sort key: a string or missing created_at sorts last.
        value = c.get("created_at")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

    clones.sort(key=_created, reverse=True)
    return clones


@app.get("/clones")
async def list_clones():
    """List stored voice clones (id, name, duration), newest first."""
    try:
        clones = await asyncio.to_thread(_list_clones)
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_list_error", request_id=request_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to list clones", "request_id": request_id})
    return {"clones": clones}


# ── GET /clones/{companion_id}/download ───────────────────────────────────────


# Clone archive format (download and import), as on Miso (#20) and XTTS. The prompt item travels as
# prompt.safetensors: ref_spk_embedding (float32; its own dtype in the metadata) and, for an ICL clone, ref_code
# (int64) as tensors, and the item's other fields as strings in the safetensors `__metadata__` header. A
# safetensors file is a JSON header plus raw tensor bytes, so parsing one never runs code. A legacy prompt.pt (a
# torch pickle) in an uploaded archive is refused unread: torch.load(weights_only=True) on untrusted bytes is
# GHSA-63cw-57p8-fm3p on the torch this image installs (cu124 stops at 2.6.0; fixed in 2.10), and an allowlist
# doesn't change that.
#
# A stored clone is the same prompt.safetensors, beside its meta.json, so this server has no unpickler to reach
# (ADR 0012). voice_clones/<id>/prompt.pt is still the clone's public voice_clone_id, but an object at that key is a
# pickle an older version wrote: never read here, only converted by migrate_clones.py.
_ARCHIVE_PROMPT = "prompt.safetensors"
_LEGACY_ARCHIVE_PROMPT = "prompt.pt"
_ARCHIVE_FORMAT = "qwen-clone"
_ARCHIVE_FORMAT_VERSION = "1"
_ARCHIVE_SPK_DTYPES = ("float32", "float16", "bfloat16")


def _to_array(tensor):
    """``(numpy array, torch dtype name)`` for a prompt tensor: floats as float32 (numpy has no bfloat16), integers
    as int64."""
    import torch

    dtype = str(tensor.dtype).removeprefix("torch.")
    target = torch.float32 if tensor.is_floating_point() else torch.int64
    return tensor.detach().cpu().to(target).contiguous().numpy(), dtype


def _from_array(array, dtype: str):
    """A validated archive array back as a CPU tensor of torch dtype *dtype*."""
    import torch

    return torch.from_numpy(array.copy()).to(getattr(torch, dtype))


def _prompt_to_safetensors(items: list) -> bytes:
    """Serialise one prompt item as prompt.safetensors, stored and archived alike."""
    from safetensors.numpy import save

    item = items[0]
    spk, spk_dtype = _to_array(item.ref_spk_embedding)
    arrays = {"ref_spk_embedding": spk}
    metadata = {
        "format": _ARCHIVE_FORMAT,
        "format_version": _ARCHIVE_FORMAT_VERSION,
        "engine": _ENGINE,
        "x_vector_only_mode": "true" if item.x_vector_only_mode else "false",
        "icl_mode": "true" if item.icl_mode else "false",
        "ref_spk_embedding_dtype": spk_dtype if spk_dtype in _ARCHIVE_SPK_DTYPES else "float32",
    }
    if item.icl_mode and item.ref_code is not None:
        arrays["ref_code"] = _to_array(item.ref_code)[0]
    if item.ref_text is not None:
        metadata["ref_text"] = item.ref_text
    return save(arrays, metadata=metadata)


def _safetensors_metadata(data: bytes) -> dict:
    """The ``__metadata__`` string map from a safetensors header, read as JSON (no tensors)."""
    if len(data) < 8:
        raise ValueError("prompt.safetensors is truncated")
    header_len = int.from_bytes(data[:8], "little")
    if header_len > len(data) - 8:
        raise ValueError("prompt.safetensors has a malformed header")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # RecursionError: JSON nested past the parser's limit
        raise ValueError(f"prompt.safetensors has a malformed header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("prompt.safetensors has a malformed header")
    metadata = header.get("__metadata__") or {}
    if not (isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values())):
        raise ValueError("prompt.safetensors metadata must map names to strings")
    return metadata


def _prompt_from_safetensors(data: bytes) -> list:
    """Parse a prompt.safetensors, uploaded or stored, into ``[VoiceClonePromptItem]``, validated by
    _validate_prompt. Only safetensors' own parser touches the bytes (into numpy arrays): no pickle, no
    torch.load. Raises ``ValueError``."""
    import numpy as np
    from safetensors.numpy import load

    metadata = _safetensors_metadata(data)
    engine = metadata.get("engine")
    if engine is not None and engine.strip().lower() not in (_ENGINE, "qwen"):
        raise ValueError(f"prompt.safetensors is a {engine[:32]!r} clone, not a Qwen one")
    try:
        arrays = load(data)
    except Exception as exc:
        raise ValueError(f"Invalid prompt.safetensors: {exc}") from exc

    def _flag(name: str) -> bool:
        value = metadata.get(name)
        if value not in ("true", "false"):
            raise ValueError(f'prompt.safetensors needs {name} as "true" or "false"')
        return value == "true"

    spk = arrays.get("ref_spk_embedding")
    if spk is None:
        raise ValueError("prompt.safetensors must contain ref_spk_embedding (is it another engine's clone?)")
    if not (spk.dtype.kind == "f" and np.isfinite(spk).all()):
        raise ValueError("prompt.safetensors's ref_spk_embedding must be a finite float tensor")
    spk_dtype = metadata.get("ref_spk_embedding_dtype", "float32")
    if spk_dtype not in _ARCHIVE_SPK_DTYPES:
        raise ValueError(f"prompt.safetensors has an unsupported ref_spk_embedding_dtype: {spk_dtype[:32]!r}")
    xvec, icl = _flag("x_vector_only_mode"), _flag("icl_mode")
    code = arrays.get("ref_code")
    if code is not None and code.dtype.kind not in "iu":
        raise ValueError("an ICL prompt.safetensors needs its ref_code as an integer tensor")

    cls = _prompt_item_cls()
    item = cls(
        ref_code=_from_array(code.astype(np.int64), "int64") if code is not None else None,
        ref_spk_embedding=_from_array(spk.astype(np.float32), spk_dtype),
        x_vector_only_mode=xvec,
        icl_mode=icl,
        ref_text=metadata.get("ref_text"),
    )
    return _validate_prompt([item], cls)


def _build_clone_zip(companion_id: str) -> bytes:
    """Bundle a stored clone as prompt.safetensors and meta.json. A clone stored without a ``meta.json`` gets a
    generated one, so the archive names its engine. The stored prompt is validated on the way."""
    import zipfile

    from botocore.exceptions import ClientError

    client = _get_s3_client()
    prompt_buf = io.BytesIO()
    try:
        client.download_fileobj(S3_BUCKET_NAME, _prompt_object(_clone_key(companion_id)), prompt_buf)
    except ClientError as exc:
        _refuse_unmigrated(_clone_key(companion_id), exc)
        raise FileNotFoundError(f"Voice clone not found: {companion_id}") from exc
    prompt_bytes = _prompt_to_safetensors(_prompt_from_safetensors(prompt_buf.getvalue()))

    meta = _read_meta(client, companion_id) or _default_meta(companion_id)
    meta.setdefault("engine", _ENGINE)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(_ARCHIVE_PROMPT, prompt_bytes)
        zf.writestr("meta.json", json.dumps(meta))
    return zip_buf.getvalue()


@app.get("/clones/{companion_id}/download", dependencies=[Depends(_clone_consumer)])
async def download_clone(companion_id: str, consumer: str | None = Depends(_clone_consumer)):
    """Download a clone's prompt and metadata as ``<companion_id>.zip``. Another consumer's clone is a 404."""
    if not _COMPANION_ID_RE.fullmatch(companion_id):
        return JSONResponse(status_code=422, content={"error": _COMPANION_ID_ERROR})

    def _download_checked() -> bytes:
        with _clone_lock(companion_id):
            if _owned_by_another(companion_id, consumer):
                raise FileNotFoundError(f"Voice clone not found: {companion_id}")
            return _build_clone_zip(companion_id)

    try:
        data = await asyncio.to_thread(_download_checked)
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except CloneNotMigratedError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_download_error", request_id=request_id, companion_id=companion_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to bundle clone", "request_id": request_id})

    headers = {"Content-Disposition": f'attachment; filename="{companion_id}.zip"'}
    return Response(content=data, media_type="application/zip", headers=headers)


# ── DELETE /clones/{companion_id} ─────────────────────────────────────────────


def _delete_clone(companion_id: str) -> int:
    """Delete every S3 object under ``voice_clones/{companion_id}/``.

    ``meta.json`` goes last, and stays if anything else could not be deleted: it records the owner, and a prompt left
    without it would be an unowned clone, open to every caller. The next delete finishes the job.
    Returns the number of objects removed and evicts the clone's cached prompt.
    Raises ``ValueError`` when ``companion_id`` is outside ``_COMPANION_ID_RE``,
    ``FileNotFoundError`` when nothing exists under the prefix, and
    ``RuntimeError`` when S3 refuses some of the objects.
    """
    if not isinstance(companion_id, str) or not _COMPANION_ID_RE.fullmatch(companion_id):
        raise ValueError(_COMPANION_ID_ERROR)
    clone_key = _clone_key(companion_id)
    with _clone_cache_lock:
        _invalidate_clone_cache_locked(clone_key)

    client = _get_s3_client()
    prefix = f"voice_clones/{companion_id}/"
    keys: list[dict] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=S3_BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append({"Key": obj["Key"]})

    if not keys:
        # Nothing is stored (removed outside this server, or by a delete that failed after S3 had acted): a cached
        # prompt must not go on speaking for a clone that is gone.
        with _clone_cache_lock:
            _invalidate_clone_cache_locked(clone_key)
        raise FileNotFoundError(f"Voice clone not found: {companion_id}")

    deleted = 0
    failed: list[str] = []
    try:
        meta = [k for k in keys if k["Key"] == _meta_key(companion_id)]
        rest = [k for k in keys if k not in meta]
        # S3 delete_objects caps at 1000/call
        for batch in [*(rest[i : i + 1000] for i in range(0, len(rest), 1000)), meta]:
            if batch is meta and failed:
                failed += [f"{k['Key']}: kept, it records the owner" for k in meta]
                break
            if not batch:
                continue
            # A per-key failure is not an exception: it comes back in "Errors".
            try:
                resp = client.delete_objects(Bucket=S3_BUCKET_NAME, Delete={"Objects": batch}) or {}
            except Exception as exc:
                failed += [f"{k['Key']}: {exc}" for k in batch]
                continue
            deleted += len(resp.get("Deleted") or [])
            failed += [f"{e.get('Key')}: {e.get('Code')}" for e in resp.get("Errors") or []]
    finally:
        with _clone_cache_lock:
            _invalidate_clone_cache_locked(clone_key)
    if failed:
        logger.error("clone_delete_partial", companion_id=companion_id, deleted=deleted, failed=failed)
        err = RuntimeError(f"{len(failed)} of {len(keys)} objects were not deleted ({'; '.join(failed[:5])})")
        err.deleted = deleted
        raise err
    return deleted


@app.delete("/clones/{companion_id}", dependencies=[Depends(_clone_consumer)])
async def delete_clone(companion_id: str, consumer: str | None = Depends(_clone_consumer)):
    """Permanently delete a stored voice clone (its prompt and ``meta.json``). Another consumer's clone is a 404.
    A partial delete (some objects refused by S3) is a 500, never ``deleted``."""
    if not _COMPANION_ID_RE.fullmatch(companion_id):
        return JSONResponse(status_code=422, content={"error": _COMPANION_ID_ERROR})

    def _delete_checked() -> int:
        with _clone_lock(companion_id):
            if _owned_by_another(companion_id, consumer):
                raise FileNotFoundError(f"Voice clone not found: {companion_id}")
            return _delete_clone(companion_id)

    try:
        objects = await asyncio.to_thread(_delete_checked)
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_delete_error", request_id=request_id, companion_id=companion_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to delete clone", "request_id": request_id})
    logger.info("voice_deleted", companion_id=companion_id, objects=objects)
    return {"status": "deleted", "companion_id": companion_id, "objects": objects}


# ── POST /clones/import ───────────────────────────────────────────────────────


def _slug_id(value: str) -> str:
    """A valid companion id (``_COMPANION_ID_RE``) from free text."""
    s = (value or "").strip().lower()
    out = "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in s).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return out[:64].strip("-") or f"imported-{int(time.time())}"


_MAX_ARCHIVE_ENTRIES = 16
# The upload itself: a prompt.safetensors at its cap plus a little for meta.json and zip overhead.
_MAX_ARCHIVE_BYTES = _MAX_PROMPT_BYTES + 1024 * 1024


class CloneExistsError(Exception):
    """The import's target companion_id already has a clone (and replace was not set)."""


def _read_member(z, name: str, limit: int) -> bytes:
    """Read one archive member, refusing it past ``limit`` bytes by its declared
    size and by what decompression actually yields (a header can lie)."""
    import zipfile

    info = z.getinfo(name)
    if info.file_size > limit:
        raise ValueError(f"{name} is unexpectedly large")
    # zipfile reads a deflated member only as far as it is asked to (limit + 1 below), but it can't bound reading a
    # bzip2, LZMA or zstd one, so the cap would not hold for those. This engine's own archives are deflated.
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(
            f"Cannot read {name} from the archive: it is compressed with a method this engine doesn't import "
            "(only stored and deflated members are read)"
        )
    try:
        with z.open(name) as f:
            data = f.read(limit + 1)
    except Exception as exc:
        # The archive is in memory, so whatever else zipfile or the decompressor raises is the archive's fault: a bad
        # CRC, an encrypted member, a corrupt or truncated stream.
        raise ValueError(f"Cannot read {name} from the archive: {exc}") from exc
    if len(data) > limit:
        raise ValueError(f"{name} is unexpectedly large")
    return data


def _parse_clone_archive(zip_bytes: bytes, companion_override: str, name_override: str) -> tuple[str, list, dict]:
    """Validate a clone archive: ``(companion_id, prompt items, source meta)``.

    Only a Qwen clone is accepted. A ``meta.json`` or prompt metadata that names another engine is refused, and
    ``prompt.safetensors`` must parse (safetensors only, never a pickle) into one valid prompt item: a Miso or
    XTTS prompt has other tensors and fails that check. An archive holding only a legacy ``prompt.pt`` is refused
    unread. Raises ``ValueError``.
    """
    import zipfile

    try:
        z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as exc:  # not a zip, or one this build can't read (a newer zip version): the archive's fault
        raise ValueError(f"Not a valid zip archive: {exc}") from exc

    names = z.namelist()
    if len(names) > _MAX_ARCHIVE_ENTRIES:
        raise ValueError(f"Archive has more than {_MAX_ARCHIVE_ENTRIES} entries")

    src_meta: dict = {}
    meta_name = next((n for n in names if n.rsplit("/", 1)[-1] == "meta.json"), None)
    if meta_name:
        meta_raw = _read_member(z, meta_name, _MAX_META_BYTES)  # oversized: ValueError → 422
        try:
            src_meta = json.loads(meta_raw.decode("utf-8"))
        except (ValueError, RecursionError):  # RecursionError: JSON nested past the parser's limit
            src_meta = {}
        if not isinstance(src_meta, dict):
            src_meta = {}
    engine = src_meta.get("engine")
    if isinstance(engine, str) and engine.strip().lower() not in ("", _ENGINE, "qwen"):
        raise ValueError(f"Archive is a {engine!r} clone; this engine only imports Qwen clones")

    def _member(basename: str):
        return next((n for n in names if n.rsplit("/", 1)[-1] == basename), None)

    prompt_name = _member(_ARCHIVE_PROMPT)
    if not prompt_name:
        if _member(_LEGACY_ARCHIVE_PROMPT):
            raise ValueError(
                "This archive holds a legacy prompt.pt (a pickle), which is no longer imported because "
                "unpickling an uploaded file can run code. Re-export the clone from a Qwen engine running "
                "this version: its download now produces prompt.safetensors."
            )
        raise ValueError(f"Archive does not contain {_ARCHIVE_PROMPT}")
    items = _prompt_from_safetensors(_read_member(z, prompt_name, _MAX_PROMPT_BYTES))

    def _text(value) -> str:
        return value.strip() if isinstance(value, str) else ""

    companion_id = _text(companion_override) or _text(src_meta.get("companion_id"))
    companion_id = _slug_id(companion_id or _text(name_override) or _text(src_meta.get("name")) or "imported-voice")
    if not _COMPANION_ID_RE.fullmatch(companion_id):  # _slug_id guarantees it; belt and braces
        raise ValueError(_COMPANION_ID_ERROR)
    return companion_id, items, src_meta


def _store_imported_clone(
    companion_id: str, items: list, src_meta: dict, name_override: str, replace: bool, owner: str | None = None
) -> dict:
    """Store a validated import. ``CloneExistsError`` if the id is taken and not ``replace``; ``FileNotFoundError``
    if another consumer owns it, whatever ``replace`` says. The caller holds the id's clone lock."""
    s3_key = _clone_key(companion_id)
    if _owned_by_another(companion_id, owner):
        raise FileNotFoundError(f"Voice clone not found: {companion_id}")
    if not replace and _clone_stored(s3_key):
        raise CloneExistsError(f"Voice clone {companion_id!r} already exists; send replace=true to overwrite")

    # Re-serialised from the validated items, so the stored prompt holds only what validation passed.
    prompt_bytes = _prompt_to_safetensors(items)

    def _number(value, default):
        # json.loads takes Infinity (and NaN), which a JSON response can't carry: keep only finite counts.
        try:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        except OverflowError:  # a JSON integer too large for a float
            ok = False
        return value if ok else default

    src_name = src_meta.get("name")
    # A lone surrogate (valid JSON, "\ud800") can't be encoded, so it would break every response naming the clone.
    src_name = src_name.encode("utf-8", "ignore").decode("utf-8").strip()[:200] if isinstance(src_name, str) else ""
    name = (name_override or "").strip() or src_name or companion_id
    # name_override skipped the round-trip above, and so can companion_id: bound whichever name was chosen.
    name = name.encode("utf-8", "ignore").decode("utf-8").strip()[:200] if isinstance(name, str) else ""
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
        "name": name,
        "num_clips": _number(src_meta.get("num_clips"), 1),
        "total_seconds": _number(src_meta.get("total_seconds"), 0),
        "has_transcript": bool(items[0].icl_mode),
        "engine": _ENGINE,
        "imported": True,
        "owner": owner,
        "consent_id": consent_id,
        "created_at": time.time(),
    }
    _store_clone_objects(companion_id, s3_key, prompt_bytes, meta, items)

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
    """Import a Qwen clone archive (the ``/clones/{id}/download`` zip).

    422 for a bad zip or anything but a valid Qwen ``prompt.safetensors`` (another
    engine's clone, or a legacy pickled ``prompt.pt``, included); 409 when the target id already has a clone,
    unless ``replace`` is true; 404 when another consumer owns it, whatever ``replace`` says; 413 for an archive over ``_MAX_ARCHIVE_BYTES``."""
    try:
        data = await read_upload(archive, _MAX_ARCHIVE_BYTES, what="clone archive")
    except (TooLarge, BadInput) as exc:
        return _upload_refused(exc)
    try:
        target, items, src_meta = await asyncio.to_thread(_parse_clone_archive, data, companion_id, voice_name)

        def _import_checked() -> dict:
            with _clone_lock(target):
                return _store_imported_clone(target, items, src_meta, voice_name, replace, owner=consumer)

        return await asyncio.to_thread(_import_checked)
    except CloneExistsError as exc:
        return JSONResponse(status_code=409, content={"error": str(exc)})
    except FileNotFoundError as exc:  # another consumer's clone
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except Exception as exc:
        request_id = uuid.uuid4().hex[:12]
        logger.error("clone_import_error", request_id=request_id, error=str(exc))
        return JSONResponse(status_code=500, content={"error": "Failed to import voice", "request_id": request_id})


# ── POST /analyze-clips ───────────────────────────────────────────────────────
# Scores candidate reference clips so a client can pick the one to clone from
# (Qwen's /clone-voice takes one clip). The quality half is engine-independent:
# clipping, usable speech length and SNR from an energy gate (numpy, no VAD
# model). The consistency half compares Qwen's own speaker embeddings (the
# x-vector create_voice_clone_prompt computes), so a clip of another voice, room
# or microphone stands out.

# Speech this long or longer counts fully towards a clip's anchor rank. Reported
# as ``gpt_cond_len`` for clients written against the XTTS response.
_ANALYZE_REF_SECONDS = 15.0
# Only this much of each clip goes to the speaker encoder.
_ANALYZE_EMBED_SECONDS = 30.0
_FRAME_S = 0.03


def _decode_clip(data: bytes):
    """``(mono float32 samples, sample_rate)`` of an uploaded clip, through argus-cortex's ``open_audio`` (see
    ``CLIP_MAX_SECONDS``): ``TooLarge`` past a cap, ``BadInput`` for anything else it refuses."""
    import numpy as np

    clip = open_audio(data, max_seconds=CLIP_MAX_SECONDS, allowed_rates=CLIP_RATES, max_bytes=CLIP_MAX_BYTES, mono=True)
    return np.ascontiguousarray(clip.samples, dtype=np.float32), clip.sample_rate


def _quick_clip_metrics(wav, sr: int) -> dict:
    """Clipping, peak, usable speech seconds and SNR of one clip.

    Speech is found with an energy gate on 30 ms frames: a frame is speech when
    it is 10 dB over the clip's noise floor (its 10th-percentile frame) and
    within 35 dB of its loud frames (95th percentile). SNR compares the speech
    frames with the frames near the floor, when there is 0.2 s of those. A clip
    with no clear floor (no pauses) counts as all speech, with no SNR."""
    import numpy as np

    m: dict = {"flags": []}
    n = int(wav.shape[0])
    mag = np.abs(wav)
    m["raw_seconds"] = round(n / sr, 2) if sr else 0.0
    m["peak"] = round(float(mag.max()) if n else 0.0, 3)
    m["clip_ratio"] = round(float((mag > 0.99).mean()) if n else 0.0, 4)
    m["speech_seconds"] = 0.0
    m["snr_db"] = None
    m["noise_floor_dbfs"] = None

    frame = max(1, int(sr * _FRAME_S))
    if n < frame:
        m["flags"].append("vad_no_speech")
        return m
    frames = wav[: (n // frame) * frame].astype(np.float64).reshape(-1, frame)
    power = np.mean(frames**2, axis=1)
    db = 10.0 * np.log10(power + 1e-12)
    floor_db, loud_db = float(np.percentile(db, 10)), float(np.percentile(db, 95))

    if loud_db < -55.0:  # nothing above a whisper of noise
        m["flags"].append("vad_no_speech")
        return m
    if loud_db - floor_db < 10.0:  # no pauses to measure a floor from
        m["speech_seconds"] = m["raw_seconds"]
        return m

    speech = db > max(floor_db + 10.0, loud_db - 35.0)
    noise = db <= floor_db + 3.0
    m["speech_seconds"] = round(float(speech.sum()) * frame / sr, 2)
    noise_power = float(power[noise].mean()) if noise.sum() * frame >= 0.2 * sr else None
    if noise_power is not None:
        m["noise_floor_dbfs"] = round(10.0 * math.log10(noise_power + 1e-12), 1)
        m["snr_db"] = round(10.0 * math.log10((float(power[speech].mean()) + 1e-12) / (noise_power + 1e-12)), 1)
    return m


def _unit_vector(embedding):
    """A speaker embedding (torch tensor or array) as a unit-length float64 numpy vector."""
    import numpy as np

    if hasattr(embedding, "detach"):
        embedding = embedding.detach().float().cpu().numpy()
    v = np.asarray(embedding, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def _score_clips(items: list[dict]) -> None:
    """Score each clip (0–100), set ``recommended``, flags and the ``_anchor`` sort key.

    The same scoring as the XTTS engine. A clip that couldn't be read scores 0, is
    never recommended and sorts last. A clip without a speaker embedding has no
    consistency evidence, so it gets none (0) rather than a neutral half."""
    for item in items:
        if any(f.startswith("unreadable") for f in item["flags"]):
            item["consistency"] = None
            item["score"] = 0
            item["_anchor"] = -1.0
            item["recommended"] = False
            item["flags"] = sorted(set(item["flags"]))
            continue
        snr = item.get("snr_db")
        q_snr = clamp01((snr - 10.0) / 25.0) if snr is not None else 0.7
        speech = item.get("speech_seconds") or 0.0
        q_dur = clamp01(speech / 6.0)
        q_clip = 1.0 - clamp01((item.get("clip_ratio") or 0.0) / 0.02)
        quality = 0.4 * q_snr + 0.35 * q_dur + 0.25 * q_clip

        cons = item.get("consistency")
        cons_norm = clamp01((cons - 0.5) / 0.45) if cons is not None else 0.0

        score = round((0.65 * quality + 0.35 * cons_norm) * 100)
        item["score"] = score
        item["_anchor"] = 0.45 * quality + 0.3 * cons_norm + 0.25 * clamp01(speech / _ANALYZE_REF_SECONDS)

        if (item.get("clip_ratio") or 0.0) > 0.01:
            item["flags"].append("clipping")
        if snr is not None and snr < 15:
            item["flags"].append("noisy")
        if speech < 3.0:  # /clone-voice refuses under 3 s; no speech at all is the shortest
            item["flags"].append("very_short")
        if cons_norm < 0.3:
            item["flags"].append("outlier")
        item["recommended"] = score >= ANALYZE_SCORE_THRESHOLD and "very_short" not in item["flags"]
        item["flags"] = sorted(set(item["flags"]))


def _analyze_clips(blobs: list[bytes], names: list[str], base) -> dict:
    """Score each candidate clip and rank them, best first. Blocking; the
    caller holds a model lease (the speaker embeddings run on the Base model)."""
    import numpy as np

    items: list[dict] = []
    embeddings: list = []
    for data, name in zip(blobs, names, strict=True):
        item: dict = {"name": name, "flags": []}
        try:
            wav, sr = _decode_clip(data)
            item.update(_quick_clip_metrics(wav, sr))
        except Exception as exc:
            item["flags"].append(f"unreadable:{str(exc)[:200]}")
            items.append(item)
            embeddings.append(None)
            continue

        emb = None
        if item["speech_seconds"] > 0:
            try:
                prompt = base.create_voice_clone_prompt(
                    (wav[: int(_ANALYZE_EMBED_SECONDS * sr)], sr), x_vector_only_mode=True
                )
                emb = _unit_vector(prompt[0].ref_spk_embedding)
            except RuntimeError as exc:
                err = str(exc).lower()
                if "out of memory" in err:
                    raise  # the route answers 503
                item["flags"].append(f"embed_failed:{str(exc)[:200]}")
            except Exception as exc:
                item["flags"].append(f"embed_failed:{str(exc)[:200]}")
        embeddings.append(emb)
        items.append(item)

    # Consistency: cosine similarity of each embedding to the centroid.
    valid = [e for e in embeddings if e is not None]
    centroid = None
    if valid:
        centroid = np.mean(valid, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    for item, emb in zip(items, embeddings, strict=True):
        item["consistency"] = (
            round(float(np.dot(emb, centroid)), 3) if (emb is not None and centroid is not None) else None
        )

    _score_clips(items)

    order = sorted(range(len(items)), key=lambda i: items[i]["_anchor"], reverse=True)
    for rank, idx in enumerate(order):
        items[idx]["rank"] = rank
    for item in items:
        item.pop("_anchor", None)

    return {
        "clips": items,
        "order": order,
        "threshold": ANALYZE_SCORE_THRESHOLD,
        "gpt_cond_len": _ANALYZE_REF_SECONDS,
        "engine": _ENGINE,
    }


@app.post("/analyze-clips")
async def analyze_clips(audio: list[UploadFile] = File(...)):
    """Score candidate reference clips and rank them, best first (no clone made).

    At most ``TTS_MAX_CLIPS`` clips of ``TTS_CLIP_MAX_BYTES`` each (413), read
    through argus-cortex's ``read_upload``. Needs the Base model (503 without it)."""
    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Models still loading"})

    clips = audio if isinstance(audio, list) else [audio]
    if not clips:
        return JSONResponse(status_code=422, content={"error": "No clips provided"})
    if len(clips) > MAX_CLIPS:
        return JSONResponse(status_code=413, content={"error": f"At most {MAX_CLIPS} clips per request"})

    blobs: list[bytes] = []
    for i, clip in enumerate(clips):
        try:
            blobs.append(await read_upload(clip, CLIP_MAX_BYTES, what=clip.filename or f"clip {i + 1}"))
        except (TooLarge, BadInput) as exc:
            return _upload_refused(exc)
    names = [clip.filename or f"clip-{i + 1}" for i, clip in enumerate(clips)]

    async with _mgr.use():
        base = _mgr.base_model
        if base is None:
            return JSONResponse(
                status_code=503, content={"error": "Base model not loaded (TTS_LOAD_MODELS=custom_voice)"}
            )
        try:
            return await _thread(_analyze_clips, blobs, names, base)
        except RuntimeError as exc:
            err = str(exc).lower()
            if "out of memory" in err:
                gpu_info = _gpu_memory_info()
                logger.error("tts_analyze_gpu_oom", error=str(exc), gpu=gpu_info)
                return JSONResponse(status_code=503, content={"error": "GPU OOM"})
            raise


# ── GET /speakers ─────────────────────────────────────────────────────────────


@app.get("/speakers")
async def list_speakers():
    """List available predefined CustomVoice speakers.

    Returns structured objects per speaker with id, name, native language (null when unknown) and the
    languages it can speak.
    Clients use it to validate a speaker name or to fill a voice picker.
    """
    if _mgr.state == ModelState.LOADING:
        return JSONResponse(status_code=503, content={"error": "Models still loading"})

    async with _mgr.use():
        if _mgr.custom_model is None:
            return JSONResponse(status_code=503, content={"error": "CustomVoice model not loaded"})

        raw_speakers = await asyncio.to_thread(_mgr.custom_model.get_supported_speakers)
    supported_langs = _get_supported_languages()

    speakers = [
        {
            "id": name,
            "name": name,
            "language": SPEAKER_NATIVE_LANGUAGE.get(name.lower()),
            "languages": supported_langs,
        }
        for name in sorted(raw_speakers)
    ]

    return {"speakers": speakers}


# ── GET /health ───────────────────────────────────────────────────────────────


def _honoured_fields() -> list[str]:
    """``HONOURED_FIELDS``, less the instruction fields when the CustomVoice model ignores instructions (0.6B: an
    ``instruction`` or ``emotion`` has no effect and a ``voice_description`` is a 422). Read from the loaded model,
    else ``TTS_MODEL_SIZE``, as ``_instruct_ignored`` does."""
    if _instruct_ignored(_mgr.custom_model):
        return [f for f in HONOURED_FIELDS if f not in _INSTRUCTION_FIELDS]
    return list(HONOURED_FIELDS)


async def _health_fields() -> dict:
    """Qwen's own ``/health`` fields, beside ServiceHealth's."""
    return {
        "engine": _ENGINE,
        "languages": _get_supported_languages(),
        "honoured_fields": _honoured_fields(),
        "model": MODEL_SIZE,
        "model_size": MODEL_SIZE,
        "device": DEVICE,
        "load_models": LOAD_MODELS,
        "default_speaker": DEFAULT_SPEAKER or None,
        "model_state": _mgr.state.value,
        "busy": _mgr._in_use > 0,
        "idle_s": _idle_s(),
        "keep_alive_gpu": KEEP_ALIVE_GPU,
        "keep_alive_cpu": KEEP_ALIVE_CPU,
        "gpu": _resident_gpu(),
        "weights": _mgr.weights,
        "image": await asyncio.to_thread(_image),
    }


async def _health_unready() -> dict | None:
    """The body of a ``503`` from ``/health``, or None while the engine serves: ``{"status": "loading"}`` while the
    models load, the body Qwen has always sent then (not ServiceHealth)."""
    return {"status": "loading"} if _mgr.state == ModelState.LOADING else None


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
# peer) with ResidentHealth's fields and the engine's own beside it. No readiness=: the 503s stay the ones above,
# which the container healthcheck reads. The check only reads state, so it is not cached.
app.add_middleware(_UnreadyHealth)
install_health(
    app,
    service="argus-echo",
    version=ECHO_VERSION,
    build=ECHO_REVISION,
    capabilities=["tts"],  # the echo contracts this engine serves (docs/api.md)
    checks={"model": _model_check},
    extra=_health_fields,
    check_ttl_s=0,
)


# ── Resident contract (argus-iris argus-http adapter) ─────────────────────────
# /health carries a ``gpu`` block (loaded, model_state, idle_s, free_vram_mb),
# POST /admin/evict demotes to CPU, /admin/unload frees the model, /admin/wake
# preloads it. The admin routes need ``Authorization: Bearer <ARGUS_ADMIN_TOKEN>``.
# They fail closed: with the token unset they answer 503 (see _require_admin below).


# /admin/* needs `Authorization: Bearer <ARGUS_ADMIN_TOKEN>` (argus-cortex's admin_bearer). With the token unset the
# routes are closed (503) unless the suite's one dev opt-out applies: ARGUS_ADMIN_INSECURE is exactly 1, the server
# listens on loopback (UVICORN_HOST; unset counts as every interface, which is what the image sets) and
# ARGUS_PUBLISHED_BIND is set and loopback. It never applies in a container. A set token always wins. All of it is
# read per request, so rotating the token needs no restart. The same rule holds on every argus-echo engine.
def _listen_host() -> str:
    return os.environ.get("UVICORN_HOST", "0.0.0.0")


_require_admin = admin_bearer(listen_host=_listen_host)


def _free_vram_mb() -> int | None:
    """Device-wide free VRAM, only when this process already holds a CUDA
    context: creating one just to answer /health would cost VRAM itself."""
    torch = sys.modules.get("torch")
    with contextlib.suppress(Exception):  # free VRAM is optional in /health
        if torch is not None and torch.cuda.is_initialized():
            return int(torch.cuda.mem_get_info()[0] / 1024**2)
    return None


def _resident_gpu() -> dict:
    """``gpu`` block for /health and the admin responses."""
    torch = sys.modules.get("torch")
    try:
        context = torch is not None and torch.cuda.is_initialized()
        mem = _gpu_memory_info() if context else None
    except Exception:
        context, mem = False, None
    return {
        **(mem or {}),
        # The process holds a CUDA context (a few hundred MB that torch can't see or free; only a restart returns it).
        # With the model off the GPU, reserved_mb is ~0 and the context is what iris measures as left (#22).
        "cuda_context": context,
        "loaded": _mgr.state in (ModelState.CPU, ModelState.GPU),
        "model_state": _mgr.state.value,
        "idle_s": _idle_s(),
        "free_vram_mb": _free_vram_mb(),
    }


def _idle_s() -> float | None:
    """Seconds since work last finished; None while busy or never used."""
    last_used = _mgr._last_used
    if not last_used or _mgr._in_use:
        return None
    return round(time.time() - last_used, 1)


@app.post("/admin/evict", dependencies=[Depends(_require_admin)])
async def admin_evict():
    """Force-demote models from GPU to CPU, freeing VRAM immediately."""
    await _mgr.demote_to_cpu()
    return {"status": "evicted", "model_state": _mgr.state.value, "gpu": _resident_gpu()}


@app.post("/admin/unload", dependencies=[Depends(_require_admin)])
async def admin_unload():
    """Fully unload models from memory (GPU + CPU). A loaded checkpoint is dropped too: the next load is stock."""
    was_loaded = _mgr.state in (ModelState.CPU, ModelState.GPU)
    await _mgr.unload(to_stock=True)
    return {
        "status": "unloaded",
        "unloaded": was_loaded,
        "model_state": _mgr.state.value,
        "gpu": _resident_gpu(),
        "weights": _mgr.weights,
    }


class LoadRequest(BaseModel):
    # A directory name under TTS_CHECKPOINT_ROOT (may be nested: "forge/run-7"); null loads the stock models.
    checkpoint: str | None = Field(default=None)


def _image() -> dict:
    """``/health``'s ``image``: the release and git revision baked in at build time (null for a local build), and the
    runtime libraries (_runtime). A container can't see its own image digest; whoever deployed it (compose, iris)
    knows that. Blocking the first time: call it in a thread.

    An unlabelled build arrives as the empty string, not an absent variable: the image's ``ARG ECHO_VERSION=``
    defaults to empty and ``ENV ECHO_VERSION=${ECHO_VERSION}`` sets it in the container. Whitening it to None here
    keeps the contract ("null when unset, e.g. a local build") at the point /health reports it."""
    return {
        "version": ECHO_VERSION or None,
        "revision": ECHO_REVISION or None,
        "runtime": _runtime(),
    }


# What shapes the audio besides the weights and the code: two builds of one revision can install different
# libraries (#32), so /health names them. Read once (importlib.metadata, and torch for CUDA and cuDNN).
RUNTIME_PACKAGES = ("qwen-tts", "transformers", "accelerate", "torchaudio", "numpy")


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


@app.post("/admin/load", dependencies=[Depends(_require_admin)])
async def admin_load(req: LoadRequest):
    """Load a fine-tuned checkpoint from ``TTS_CHECKPOINT_ROOT`` into the slot its ``tts_model_type`` names (or the
    stock models, for ``null``) onto ``TTS_DEVICE``, replacing what is loaded, and hash its files.

    400 a name that escapes the root, 404 no such checkpoint, 422 not a Qwen3-TTS base/custom_voice model
    directory, 409 busy (a request holds the models; nothing changes), 503 no checkpoint root configured, 500 the
    load failed (nothing is loaded and the stock models are selected)."""
    selected = None
    if req.checkpoint is not None:
        try:
            path, slot = _resolve_checkpoint(req.checkpoint)
        except CheckpointRefused as exc:
            logger.warning("tts_checkpoint_refused", checkpoint=req.checkpoint, status=exc.status, error=str(exc))
            return JSONResponse(status_code=exc.status, content={"error": str(exc)})
        selected = (req.checkpoint, path, slot)
    try:
        loaded = await _mgr.load_weights(selected)
    except Exception as exc:
        logger.error("tts_checkpoint_load_failed", checkpoint=req.checkpoint, error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": f"loading {req.checkpoint or 'the stock models'} failed: {exc}",
                "model_state": _mgr.state.value,
                "weights": _mgr.weights,
            },
        )
    if not loaded:
        return JSONResponse(
            status_code=409,
            content={"status": "busy", "active": _mgr._in_use, "model_state": _mgr.state.value},
        )
    logger.info("tts_checkpoint_loaded", checkpoint=req.checkpoint, slot=selected[2] if selected else None)
    return {
        "status": "loaded",
        "slot": selected[2] if selected else None,
        "model_state": _mgr.state.value,
        "weights": _mgr.weights,
        "gpu": _resident_gpu(),
    }


@app.post("/admin/wake", dependencies=[Depends(_require_admin)])
async def admin_wake():
    """Load models and promote to GPU."""
    await _mgr.ensure_gpu()
    return {"status": "ready", "model_state": _mgr.state.value, "gpu": _resident_gpu()}
