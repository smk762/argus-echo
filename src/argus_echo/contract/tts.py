"""The ``tts`` contract: what every text-to-speech engine speaks.

Each engine (Miso, XTTS-v2, Qwen3-TTS) is its own server with its own Python environment, so they share this
contract rather than code. A client written against it can switch engines by changing a URL. The full reference,
with every route and status code, is ``docs/api.md``.

- ``POST /synthesise`` takes a :class:`SynthesiseRequest` and returns ``audio_url`` (a WAV in the engine's storage),
  plus ``engine``, ``model``, ``clone`` and ``renderer`` so a client can label the utterance (:class:`SynthesiseResponse`).
- ``POST /synthesise/stream`` takes the same body and streams raw PCM. The format is in the response headers
  (:class:`StreamFormat`): 24 kHz mono little-endian float32 on every engine today. The same provenance is in
  ``X-Echo-Engine``, ``X-Echo-Model``, ``X-Echo-Clone`` and ``X-Echo-Renderer``, and ``X-Echo-Watermark``
  (:func:`stream_watermark`) says whether that stream carries an AI-generated-audio watermark. **Watermarking is a
  per route property, not per engine**: Miso marks its ``/synthesise`` clip with SilentCipher and leaves
  ``/synthesise/stream`` unmarked, so the header describes the stream route only and never the engine. A client that
  treats an engine as watermarked and plays its stream gets unmarked audio. Both synthesis routes are open
  on Miso, XTTS and Qwen while ``ARGUS_ECHO_API_TOKEN`` is unset and the bind is loopback, except that an owned clone
  speaks only for its owner's consumer token; a set ``ARGUS_ECHO_API_TOKEN``, or a bind that is not loopback, requires
  ``Authorization: Bearer`` with ``ARGUS_ECHO_API_TOKEN`` or a consumer's ``ARGUS_ECHO_CLONE_TOKENS`` token. On Grok, where
  each utterance is billed, they take the clone routes' consumer token.
- ``GET /speakers``, ``GET /clones``, ``POST /clone-voice`` and the ``/clones/*`` routes manage voices. ``POST /clone-voice``,
  ``POST /clones/import``, ``GET /clones/{id}/download`` and ``DELETE /clones/{id}`` take ``Authorization: Bearer``
  with a named consumer's token from ``ARGUS_ECHO_CLONE_TOKENS`` (401 without one; 503 while none is configured, unless
  ``ARGUS_ECHO_CLONE_INSECURE=1`` on a loopback bind); the consumer is the clone's ``owner`` in its metadata.
  ``POST /clone-voice`` also takes optional ``consent_id`` (the consent record id); it is stored with the clone.
  ``POST /clones/import`` keeps the one in the archive's ``meta.json``. ``ARGUS_ECHO_REQUIRE_CONSENT=1`` refuses a
  clone, or an imported archive, that names none.
- ``GET /health`` is argus-cortex's :class:`~argus_cortex.gpu_wire.ResidentHealth`, plus engine fields
  (``engine``, ``model``, ``device``), the languages and request fields the engine supports (:class:`EngineSupport`,
  as ``languages`` and ``honoured_fields``), the image identity (:class:`ImageIdentity`, as ``image``) and, on engines
  that load checkpoints, the loaded weights (:class:`Weights`, as ``weights``). ``POST /admin/{unload,evict,wake}``
  and ``POST /admin/load`` (:class:`LoadCheckpointRequest`; XTTS and Qwen) take
  ``Authorization: Bearer $ARGUS_ADMIN_TOKEN`` and are closed (503) while it is unset.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, field_validator

SAMPLE_RATE_HEADER = "X-Sample-Rate"
AUDIO_FORMAT_HEADER = "X-Audio-Format"
CHANNELS_HEADER = "X-Channels"
#: On a stream (XTTS, Qwen): the checkpoint generating it, percent-encoded; empty for stock weights.
CHECKPOINT_HEADER = "X-Echo-Checkpoint"
#: On a stream (XTTS, Qwen): the fingerprint of the weights generating it (see :func:`weights_fingerprint`).
WEIGHTS_HEADER = "X-Echo-Weights"
#: On a stream (Qwen): the model slot generating it, ``base`` or ``custom_voice``. Other engines send the model name,
#: percent-encoded.
MODEL_HEADER = "X-Echo-Model"
#: On every engine's ``/synthesise/stream`` response only: whether the streamed audio carries an AI-generated-audio
#: watermark, one of :data:`WATERMARKS`. It describes that route, not the engine: Miso's ``/synthesise`` is marked and
#: its stream says ``none`` (watermarking is a per route property, not per engine).
WATERMARK_HEADER = "X-Echo-Watermark"

#: ``none``: the stream is not watermarked, so a client that must disclose AI audio labels it itself. ``unknown``: a
#: third party rendered it and the engine can't say. An engine from before the header sends nothing: also unknown.
#: Either value describes ``/synthesise/stream`` alone: Miso's ``/synthesise`` marks the stored clip while its stream
#: is unmarked, so "the engine is watermarked" does not make a stream marked.
WATERMARKS = ("none", "unknown")
#: On every TTS stream: the engine that served it (``miso``, ``xtts-v2``, ``qwen-tts``, ``grok``).
ENGINE_HEADER = "X-Echo-Engine"
#: On every TTS stream: the ``voice_clone_id`` that spoke it, percent-encoded; empty when no clone was used.
CLONE_HEADER = "X-Echo-Clone"
#: On every TTS stream: who rendered the audio. ``local`` on Miso, XTTS and Qwen; ``xai`` on Grok.
RENDERER_HEADER = "X-Echo-Renderer"

#: Bytes per sample for each ``X-Audio-Format`` an engine may send.
SAMPLE_WIDTH = {"pcm_f32le": 4, "pcm_s16le": 2}

#: The largest ``seed`` (numpy's legacy seed range, so every engine can seed every RNG it uses).
SEED_MAX = 2**32 - 1

#: The contract's ``speed`` range (xAI's, which Grok relays to). Engines clamp a value outside it rather than refuse
#: it, and treat an unset, non-positive or non-finite one as ``1.0``; see :func:`effective_speed`.
SPEED_MIN, SPEED_MAX = 0.7, 1.5

#: Loads a fine-tuned checkpoint (XTTS, Qwen); see :class:`LoadCheckpointRequest`.
LOAD_PATH = "/admin/load"


class SynthesiseRequest(BaseModel):
    """The body of ``POST /synthesise`` and ``POST /synthesise/stream``.

    These fields are accepted by every engine. An engine ignores the ones it has no use for rather than refusing
    them (Miso and XTTS ignore ``voice_description``, ``instruction`` and ``emotion``; Miso and Qwen ignore
    ``device``), so one request works everywhere. Engine-specific fields (Miso's ``temperature``, ``topk`` and
    ``context``) pass through as extras.
    """

    model_config = ConfigDict(extra="allow")

    text: str = Field(min_length=1, description="What to say.")
    voice_clone_id: str | None = Field(None, description="A stored clone (``GET /clones``); wins over ``speaker``.")
    speaker: str | None = Field(None, description="A built-in speaker (``GET /speakers``).")
    language: str = Field("en", description="ISO language code. Miso speaks English only.")
    voice_description: str | None = Field(None, description="Qwen3-TTS: describe a voice to design.")
    instruction: str | None = Field(None, description="Qwen3-TTS: delivery instruction for a built-in speaker.")
    emotion: str = Field("neutral", description="Qwen3-TTS: delivery hint.")
    speed: float | None = Field(
        None,
        description=(
            f"Speaking-rate multiplier, {SPEED_MIN} to {SPEED_MAX} (clamped, not refused; unset, non-positive or "
            "non-finite is 1.0). XTTS applies it in inference, Grok passes it to xAI, and Miso and Qwen time-stretch "
            "their output (pitch kept). 1.0 leaves the audio untouched."
        ),
    )

    @field_validator("speed")
    @classmethod
    def _finite_speed(cls, value: float | None) -> float | None:
        # JSON can carry NaN/Infinity; the description says those become 1.0, so drop them here.
        if value is not None and not math.isfinite(value):
            return None
        return value

    device: Literal["cpu"] | None = Field(
        None,
        description=(
            'XTTS: "cpu" runs without promoting the model to the GPU (a client sends it when argus-iris refuses its '
            "GPU lease). Miso and Qwen ignore it."
        ),
    )
    seed: int | None = Field(
        None,
        ge=0,
        le=SEED_MAX,
        description=(
            "Seeds the sampler (python, numpy, torch CPU and CUDA) for this request, on every engine. What it makes "
            "reproducible differs by engine and route: see docs/api.md."
        ),
    )


def effective_speed(speed: float | None) -> float:
    """The speaking rate an engine applies for a request's ``speed``: clamped to [:data:`SPEED_MIN`,
    :data:`SPEED_MAX`], and ``1.0`` when unset, non-positive or non-finite."""
    if speed is None or not math.isfinite(speed) or speed <= 0:
        return 1.0
    return min(SPEED_MAX, max(SPEED_MIN, float(speed)))


class LoadCheckpointRequest(BaseModel):
    """The body of ``POST /admin/load`` (XTTS, Qwen): a checkpoint directory under the engine's checkpoint root
    (``XTTS_CHECKPOINT_ROOT``, ``TTS_CHECKPOINT_ROOT``), or ``None`` for the stock weights."""

    checkpoint: str | None


class WeightFile(BaseModel):
    """One file the loaded weights were read from, hashed once when they were loaded."""

    model_config = ConfigDict(extra="allow")

    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int | None = Field(None, ge=0)


def weights_fingerprint(files: Iterable[WeightFile | Mapping[str, str]], slot: str | None = None) -> str:
    """The fingerprint of a set of weight files, as the engines compute it (docs/api.md, "Weights fingerprint").

    One line ``<name>:<sha256>`` per file, ``name`` exactly as ``/health`` lists it (Qwen's slot prefix kept), the
    lines sorted byte-wise as UTF-8, each ending in ``\\n`` (the last one too); the sha256 of those bytes, lowercase
    hex. *slot* keeps only the files named ``<slot>/...`` (Qwen's per-model fingerprint)."""
    pairs = [(f.name, f.sha256) if isinstance(f, WeightFile) else (f["name"], f["sha256"]) for f in files]
    if slot is not None:
        pairs = [(n, s) for n, s in pairs if n.startswith(f"{slot}/")]
    return hashlib.sha256(b"".join(sorted(f"{n}:{s}\n".encode() for n, s in pairs))).hexdigest()


class ModelWeights(BaseModel):
    """One loaded model in Qwen's ``weights.models``: the checkpoint it was loaded from (``None`` = stock) and its
    fingerprint (:func:`weights_fingerprint` over its ``<slot>/`` files)."""

    checkpoint: str | None = None
    fingerprint: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")


class Weights(BaseModel):
    """``GET /health``'s ``weights``: the selected checkpoint (``None`` = stock), the files its last load read and
    their :func:`weights_fingerprint`. ``files`` and ``fingerprint`` are ``None`` until those weights have been
    loaded (engines load lazily). Qwen adds ``models``, per loaded slot (``base``, ``custom_voice``)."""

    checkpoint: str | None = None
    fingerprint: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    files: list[WeightFile] | None = None
    models: dict[str, ModelWeights] | None = None


class SynthesiseResponse(BaseModel):
    """The body of a ``POST /synthesise`` answer. ``checkpoint`` and ``weights_fingerprint`` name the weights that
    generated the utterance, read under its model lease (XTTS, Qwen; Miso reports none). Every TTS engine returns
    ``engine``, ``model`` (Qwen's slot, XTTS's checkpoint or ``xtts-v2``, Miso's ``ARGUS_ECHO_MISO_MODEL``, Grok's voice id),
    ``clone`` (the ``voice_clone_id``, or ``None``) and ``renderer`` (``local`` or ``xai``) so a client can label
    generated speech. Pin these, not a ``/health`` read, since another client can load other weights between."""

    model_config = ConfigDict(extra="allow")

    audio_url: str
    duration: float | None = None
    duration_seconds: float | None = None
    format: str | None = None
    seed: int | None = None
    device: str | None = None
    model: str | None = None
    checkpoint: str | None = None
    weights_fingerprint: str | None = None
    engine: str | None = None
    clone: str | None = None
    renderer: str | None = None


def stream_identity(headers: Mapping[str, str]) -> dict[str, str | None]:
    """Provenance from a ``/synthesise/stream`` response's headers (``None`` where absent or empty; the model,
    checkpoint and clone are percent-decoded)."""
    lower = {k.lower(): v for k, v in headers.items()}
    model = lower.get(MODEL_HEADER.lower()) or None
    checkpoint = lower.get(CHECKPOINT_HEADER.lower()) or None
    clone = lower.get(CLONE_HEADER.lower()) or None
    return {
        "engine": lower.get(ENGINE_HEADER.lower()) or None,
        "model": unquote(model) if model else None,
        "checkpoint": unquote(checkpoint) if checkpoint else None,
        "weights_fingerprint": lower.get(WEIGHTS_HEADER.lower()) or None,
        "clone": unquote(clone) if clone else None,
        "renderer": lower.get(RENDERER_HEADER.lower()) or None,
    }


def stream_watermark(headers: Mapping[str, str]) -> str:
    """A ``/synthesise/stream`` response's ``X-Echo-Watermark``; ``unknown`` if it is absent. Raises ``ValueError`` for
    a value outside :data:`WATERMARKS`.

    The value describes this stream, not the engine: ``none`` means the streamed audio is unmarked even where the
    engine marks its ``/synthesise`` clip (Miso), so a caller that must disclose AI audio labels the audio itself."""
    value = {k.lower(): v for k, v in headers.items()}.get(WATERMARK_HEADER.lower(), "unknown")
    if value not in WATERMARKS:
        raise ValueError(f"unknown {WATERMARK_HEADER} {value!r}; expected one of: {', '.join(WATERMARKS)}")
    return value


class ImageIdentity(BaseModel):
    """``GET /health``'s ``image``: the release and git revision baked into the engine image (``None`` for a local
    build), and ``runtime``: the library versions that shape the output (``python``, ``torch``, ``cuda``, ``cudnn``
    and the engine's own libraries; ``None`` for one that isn't installed). Two builds of one revision can install
    different libraries, so reproducibility claims compare ``runtime`` too. A running container can't know its own
    digest; whoever deployed it can."""

    version: str | None = None
    revision: str | None = None
    runtime: dict[str, str | None] | None = None


class EngineSupport(BaseModel):
    """What an engine speaks and applies, from ``GET /health`` (beside ``capabilities``), so a client needn't keep a
    per-engine table. Both are ``None`` on an engine from before they were added.

    ``languages``: the ``language`` codes the engine accepts, as it names them (Grok's carry xAI's regions,
    ``pt-BR``; XTTS's Chinese is ``zh-cn``, though it takes ``zh`` too). A TTS engine refuses any other with ``422``;
    an STT engine (Whisper) also detects the language when none is given.

    ``honoured_fields``: the optional :class:`SynthesiseRequest` fields (and engine-specific extras, such as Miso's
    ``temperature``) that the engine applies. It accepts and ignores the contract's other fields. TTS engines only."""

    languages: list[str] | None = None
    honoured_fields: list[str] | None = None


class StreamFormat(BaseModel):
    """The PCM layout of a ``/synthesise/stream`` response, read from its headers."""

    model_config = ConfigDict(frozen=True)

    sample_rate: int = Field(gt=0)
    audio_format: str
    channels: int = Field(gt=0)

    @field_validator("audio_format")
    @classmethod
    def _known_audio_format(cls, value: str) -> str:
        if value not in SAMPLE_WIDTH:
            known = ", ".join(sorted(SAMPLE_WIDTH))
            raise ValueError(f"unsupported audio format {value!r}; expected one of: {known}")
        return value

    @property
    def sample_width(self) -> int:
        """Bytes per sample."""
        return SAMPLE_WIDTH[self.audio_format]

    def seconds(self, n_bytes: int) -> float:
        """Duration of *n_bytes* of audio in this format."""
        return n_bytes / (self.sample_width * self.channels * self.sample_rate)

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> StreamFormat:
        """Parse the stream headers. Raises ``ValueError`` if one is missing or malformed."""
        lower = {k.lower(): v for k, v in headers.items()}
        try:
            return cls(
                sample_rate=int(lower[SAMPLE_RATE_HEADER.lower()]),
                audio_format=lower[AUDIO_FORMAT_HEADER.lower()],
                channels=int(lower[CHANNELS_HEADER.lower()]),
            )
        except KeyError as exc:
            raise ValueError(f"missing stream header {exc.args[0]!r}") from None
