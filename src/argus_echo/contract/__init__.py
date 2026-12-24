"""The HTTP contracts argus-echo engines speak, one module per capability.

- :mod:`argus_echo.contract.tts`: text to speech (Miso, XTTS-v2, Qwen3-TTS).
- :mod:`argus_echo.contract.stt`: speech to text (the Whisper engine).

An engine names the capabilities it serves in ``GET /health`` (``capabilities``). ``argus-echo check`` falls back to
``tts`` for one that names none, and says so. The TTS names are re-exported here so ``from argus_echo.contract import SynthesiseRequest`` keeps working.
"""

from __future__ import annotations

from argus_echo.contract.tts import (
    AUDIO_FORMAT_HEADER,
    CHANNELS_HEADER,
    CHECKPOINT_HEADER,
    CLONE_HEADER,
    ENGINE_HEADER,
    LOAD_PATH,
    MODEL_HEADER,
    RENDERER_HEADER,
    SAMPLE_RATE_HEADER,
    SAMPLE_WIDTH,
    SEED_MAX,
    SPEED_MAX,
    SPEED_MIN,
    WATERMARK_HEADER,
    WATERMARKS,
    WEIGHTS_HEADER,
    EngineSupport,
    ImageIdentity,
    LoadCheckpointRequest,
    ModelWeights,
    StreamFormat,
    SynthesiseRequest,
    SynthesiseResponse,
    WeightFile,
    Weights,
    effective_speed,
    stream_identity,
    stream_watermark,
    weights_fingerprint,
)

#: The capabilities an engine may advertise in ``GET /health``.
CAPABILITIES = ("tts", "stt")

#: The fallback ``argus-echo check`` uses, and reports, for an engine that names no capabilities.
DEFAULT_CAPABILITIES = ("tts",)

__all__ = [
    "AUDIO_FORMAT_HEADER",
    "CAPABILITIES",
    "CHANNELS_HEADER",
    "CHECKPOINT_HEADER",
    "CLONE_HEADER",
    "DEFAULT_CAPABILITIES",
    "ENGINE_HEADER",
    "LOAD_PATH",
    "MODEL_HEADER",
    "RENDERER_HEADER",
    "SAMPLE_RATE_HEADER",
    "SAMPLE_WIDTH",
    "SEED_MAX",
    "SPEED_MAX",
    "SPEED_MIN",
    "WATERMARKS",
    "WATERMARK_HEADER",
    "WEIGHTS_HEADER",
    "EngineSupport",
    "ImageIdentity",
    "LoadCheckpointRequest",
    "ModelWeights",
    "StreamFormat",
    "SynthesiseRequest",
    "SynthesiseResponse",
    "WeightFile",
    "Weights",
    "effective_speed",
    "stream_identity",
    "stream_watermark",
    "weights_fingerprint",
]
