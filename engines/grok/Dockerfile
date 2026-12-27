# syntax=docker/dockerfile:1
#
# argus-echo's hosted text-to-speech engine: a relay to Grok Voice (xAI's /v1/tts) behind the tts contract.
# No model and no GPU: every utterance is rendered by xAI with the operator's XAI_API_KEY, at xAI's price.
# Build:
#   docker build engines/grok
#
# This image ships only Python libraries under permissive licences (MIT, BSD, Apache-2.0). Speech it produces is
# subject to xAI's terms of service.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY declared.py grok_server.py ./

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo \
    && mkdir -p /data && chown echo:echo /data

# The release and git revision (release.yml passes both), reported in /health as `image`; empty for a local build.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION} \
    GROK_DATA_DIR=/data

EXPOSE 8031

ENV HOME=/home/echo
USER echo

CMD ["uvicorn", "grok_server:app", "--host", "0.0.0.0", "--port", "8031"]
