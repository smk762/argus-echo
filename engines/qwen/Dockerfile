# syntax=docker/dockerfile:1
#
# argus-echo's Qwen3-TTS engine. Build from the repo root:
#   docker build -f engines/qwen/Dockerfile engines/qwen
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app

# sox is required by qwen-tts for audio processing
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends sox libsox-dev

# Every package's exact version (#32): every install below are constrained by it, so a revision implies its
# library stack. See the file's header for how it was made and how to change it.
COPY constraints.txt /tmp/constraints.txt

# setuptools first, from PyPI at its pinned version: torch needs it, the base image doesn't bring it, and the
# PyTorch index used below carries only old releases of it.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt setuptools

# torch + torchaudio with CUDA support (build arg selects wheel index)
ARG TTS_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt torch torchaudio --index-url "${TTS_TORCH_INDEX_URL}"

# FastAPI + runtime deps; argus-cortex for the admin bearer check.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt fastapi "uvicorn[standard]" structlog python-multipart \
        "argus-cortex[server,remote,yaml]>=0.23.0,<0.24"

# TTS-specific packages
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt transformers accelerate librosa soundfile sox onnxruntime einops boto3 safetensors

# qwen-tts without its dependencies (all but gradio are installed above): gradio, which only qwen-tts's demo CLI
# imports, needs orjson, and every orjson release is vulnerable with no fix (CVE-2026-111182 and others).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt --no-deps qwen-tts

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo
ENV HOME=/home/echo
USER echo

# Bake both model variants into the image so first-run is instant (as echo: into its HF cache).
ARG TTS_MODEL_SIZE=0.6b
RUN python -c "\
from qwen_tts import Qwen3TTSModel; \
size='${TTS_MODEL_SIZE}'.upper(); \
revs={'0.6B':('5d83992436eae1d760afd27aff78a71d676296fc','85e237c12c027371202489a0ec509ded67b5e4b5'),'1.7B':('fd4b254389122332181a7c3db7f27e918eec64e3','0c0e3051f131929182e2c023b9537f8b1c68adfe')}[size]; \
Qwen3TTSModel.from_pretrained(f'Qwen/Qwen3-TTS-12Hz-{size}-Base', revision=revs[0]); \
Qwen3TTSModel.from_pretrained(f'Qwen/Qwen3-TTS-12Hz-{size}-CustomVoice', revision=revs[1])"

COPY declared.py tts_server.py migrate_clones.py ./

# The image's identity, reported in /health as `image` (null when unset, e.g. a local build). release.yml passes the
# release tag and commit; a container can't read its own digest. Last, so a new revision rebuilds only this layer.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION}

EXPOSE 8031

ENV TTS_MODEL_SIZE=${TTS_MODEL_SIZE}
ENV TTS_DEVICE=cuda:0

# uvicorn takes its listen address from UVICORN_HOST, which the admin gate reads too (admin_bearer's listen_host):
# one value, so the gate can't believe in a loopback listener the server doesn't have.
ENV UVICORN_HOST=0.0.0.0
CMD ["uvicorn", "tts_server:app", "--port", "8031"]
