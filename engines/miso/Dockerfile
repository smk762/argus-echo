# syntax=docker/dockerfile:1
#
# argus-echo's Miso TTS 8B engine (same :8031 HTTP contract as the other engines).
# compose.yaml builds this; ./run_server.sh runs the same server in a uv venv on
# the host instead. The model is NOT baked in (it is ~33 GB F32) —
# mount an HF cache volume so first run downloads once and later runs reuse it.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

WORKDIR /app

# ffmpeg: torchaudio decode of uploaded mp3/m4a/ogg reference clips.
# libsndfile1: soundfile WAV encode. git: the silentcipher git dependency.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 git build-essential curl

# uv for the lockfile-driven env (pins torch==2.9.1 + the Miso deps). Copied from astral's image at an exact
# version and digest, never a live install script piped into sh: the build runs only the uv it names.
COPY --from=ghcr.io/astral-sh/uv:0.11.9@sha256:6b6fa841d71a48fbc9e2c55651c5ad570e01104d7a7d701f57b2b22c0f58e9b1 \
    /uv /uvx /usr/local/bin/

# Resolve the environment from the repo's pyproject/uv.lock first (better layer
# caching), then add the server runtime deps. --locked: a uv.lock that no longer matches pyproject.toml fails the build.
COPY pyproject.toml uv.lock .python-version server-constraints.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --python 3.12 --no-install-project
# server-constraints.txt pins what these add beyond uv.lock (#32), so a revision implies its whole stack.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -c server-constraints.txt setuptools fastapi "uvicorn[standard]" python-multipart structlog \
        boto3 silero-vad pyloudnorm noisereduce httpx

# App code (generator.py carries the low-RAM meta-load + ungated-tokenizer patch).
COPY generator.py models.py moshi_compat.py watermarking.py stt_opt_in.py declared.py miso_server.py migrate_clones.py ./

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo \
    && mkdir -p /data /hf-cache && chown echo:echo /data /hf-cache

# Ungated Llama-3.2 tokenizer mirror (meta-llama is gated); override if you have
# Meta access. HF cache + model dir are mounted at runtime (see compose).
ENV MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B \
    MISO_TTS_TOKENIZER_REVISION=9535bd9b1d1dea6acafbdc4813b728796aeb28da \
    MISO_DEVICE=cuda \
    MISO_PORT=8031 \
    HF_HOME=/hf-cache \
    MISO_DATA_DIR=/data \
    NO_TORCH_COMPILE=1 \
    PYTHONUNBUFFERED=1

# The image's identity, reported in /health as `image` (null when unset, e.g. a local build). release.yml passes the
# release tag and commit; a container can't read its own digest. Last, so a new revision rebuilds only this layer.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION}

EXPOSE 8031

ENV HOME=/home/echo
USER echo

# The server listens on loopback unless UVICORN_HOST says otherwise; the admin gate reads it too (admin_bearer's
# listen_host). A container's port is published by compose, on ECHO_BIND.
ENV UVICORN_HOST=0.0.0.0

# Invoke the venv interpreter directly rather than `uv run` — the server deps
# (fastapi/uvicorn/…) are added via `uv pip install` and are NOT in pyproject,
# so a `uv run` lockfile re-sync could evict them.
CMD ["/app/.venv/bin/python", "miso_server.py"]
