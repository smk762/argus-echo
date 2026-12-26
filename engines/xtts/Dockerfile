# syntax=docker/dockerfile:1
#
# argus-echo's Coqui XTTS-v2 engine: zero-shot voice cloning with real streaming
# output, behind the same HTTP contract as the other engines. The build context is
# engines/xtts; from the repo root:
#   docker build -f engines/xtts/Dockerfile engines/xtts
#
# The XTTS-v2 weights are under the Coqui Public Model License (non-commercial);
# building this image accepts it (COQUI_TOS_AGREED below).
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app

# Build/runtime libs: espeak-ng (XTTS phonemiser), libsndfile (soundfile),
# ffmpeg (torchaudio decode of uploaded mp3/m4a/ogg reference clips),
# git (some TTS deps), build-essential (native wheels).
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        espeak-ng libsndfile1 ffmpeg git build-essential

# Every package's exact version (#32): both installs below are constrained by it, so a revision implies its
# library stack. See the file's header for how it was made and how to change it.
COPY constraints.txt /tmp/constraints.txt

# setuptools first, from PyPI at its pinned version: torch needs it, the base image doesn't bring it, and the
# PyTorch index used below carries only old releases of it.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt setuptools

# torch + torchaudio with CUDA support (build arg selects wheel index).
ARG XTTS_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt torch torchaudio --index-url "${XTTS_TORCH_INDEX_URL}"

# FastAPI runtime + the maintained Coqui fork (`coqui-tts`, not the archived
# `TTS`). boto3 for MinIO uploads; soundfile for WAV encode.
#
# transformers is pinned to the last 4.x release: coqui-tts has no upper bound
# and would otherwise pull transformers 5.x, which (a) removed isin_mps_friendly
# that XTTS imports and (b) broke XTTS streaming (do_stream). 4.57.5 satisfies
# both the import and our inference_stream() path.
#
# silero-vad + pyloudnorm + noisereduce power the reference-clip preprocessor
# (VAD silence trimming, LUFS loudness normalisation, and stationary denoise of
# HVAC hum seeded from the VAD gaps). The silero-vad wheel bundles its model, so
# no network/torch.hub fetch is needed at runtime.
#
# spacy: xtts_server.py synthesises with enable_text_splitting=True, and coqui-tts splits text longer than the
# language's character limit (250 for English) into sentences with spaCy, which it doesn't declare as a dependency
# (only its zh/languages extras pull spaCy in). Without it, any utterance over the limit fails with
# "enable_text_splitting=True requires Spacy". The sentencizer needs no downloaded language model.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -c /tmp/constraints.txt fastapi "uvicorn[standard]" structlog python-multipart \
        coqui-tts "transformers==4.57.5" boto3 soundfile safetensors spacy \
        silero-vad pyloudnorm noisereduce "argus-cortex[server,remote,yaml]>=0.23.0,<0.24"

# Accept the Coqui Public Model License non-interactively so the model can be
# fetched at build time and at runtime without a TTY prompt.
ENV COQUI_TOS_AGREED=1
ENV XTTS_MODEL=tts_models/multilingual/multi-dataset/xtts_v2

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo
ENV HOME=/home/echo
USER echo

# Bake the XTTS-v2 weights into the image so first-run is instant (as echo: under its home).
# The Coqui registry name is mutable. Fetch one Hugging Face commit and refuse the layer
# unless every weight file matches the SHA-256s recorded in xtts_v2.sha256.
ARG XTTS_HF_REPO=coqui/XTTS-v2
ARG XTTS_HF_REVISION=6c2b0d75eae4b7047358e3b6bd9325f857d43f77
ENV XTTS_WEIGHTS_DIR=/home/echo/.local/share/xtts-v2 \
    XTTS_HF_REPO=${XTTS_HF_REPO} \
    XTTS_HF_REVISION=${XTTS_HF_REVISION}
COPY xtts_v2.sha256 verify_xtts_weights.py /tmp/
RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('${XTTS_HF_REPO}', revision='${XTTS_HF_REVISION}', local_dir='${XTTS_WEIGHTS_DIR}')" \
 && python /tmp/verify_xtts_weights.py --manifest /tmp/xtts_v2.sha256 --root "${XTTS_WEIGHTS_DIR}"

COPY declared.py xtts_server.py migrate_clones.py ./

# The image's identity, reported in /health as `image` (null when unset, e.g. a local build). release.yml passes the
# release tag and commit; a container can't read its own digest. Last, so a new revision rebuilds only this layer.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION}

EXPOSE 8031

ENV XTTS_DEVICE=cuda:0

# uvicorn takes its listen address from UVICORN_HOST, which the admin gate reads too (admin_bearer's listen_host):
# one value, so the gate can't believe in a loopback listener the server doesn't have.
ENV UVICORN_HOST=0.0.0.0
CMD ["uvicorn", "xtts_server:app", "--port", "8031"]
