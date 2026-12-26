# syntax=docker/dockerfile:1
#
# argus-echo's speech-to-text engine: faster-whisper running Whisper large-v3-turbo (CTranslate2).
# Build from the repo root:
#   docker build -f engines/whisper/Dockerfile engines/whisper
#
# Whisper's weights and faster-whisper are MIT; the CTranslate2 conversion used here
# (mobiuslabsgmbh/faster-whisper-large-v3-turbo) is MIT too.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app

# POST /transcriptions decodes audio that isn't WAV/FLAC with the ffmpeg CLI (pipe-only, demuxer allowlist).
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install huggingface_hub
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# CTranslate2 finds cuBLAS and cuDNN in the nvidia-* wheels.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.13/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.13/site-packages/nvidia/cudnn/lib

# The weights, pinned to one commit of the repo and baked in so first use needs no network.
ARG STT_MODEL=mobiuslabsgmbh/faster-whisper-large-v3-turbo
ARG STT_MODEL_REVISION=0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf
RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('${STT_MODEL}', revision='${STT_MODEL_REVISION}', local_dir='/models/whisper')"
ENV STT_MODEL=${STT_MODEL} STT_MODEL_REVISION=${STT_MODEL_REVISION} STT_MODEL_PATH=/models/whisper

# VRAM cap: CTranslate2's caching allocator keeps at most 200 MiB of freed blocks cached
# (bin_growth,min_bin,max_bin,max_cached_bytes), so the footprint stays near the working set.
ENV CT2_CUDA_ALLOCATOR=cub_caching CT2_CUDA_CACHING_ALLOCATOR_CONFIG=4,3,12,209715200

COPY declared.py stt_server.py ./

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo

# The release and git revision (release.yml passes both), reported in /health as `image`; empty for a local build.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION}

EXPOSE 8031
ENV STT_DEVICE=cuda

ENV HOME=/home/echo
USER echo

# uvicorn takes its listen address from UVICORN_HOST, which the admin gate reads too (admin_bearer's listen_host):
# one value, so the gate can't believe in a loopback listener the server doesn't have.
ENV UVICORN_HOST=0.0.0.0
CMD ["uvicorn", "stt_server:app", "--port", "8031"]
