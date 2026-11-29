# syntax=docker/dockerfile:1
#
# argus-echo's hosted text-to-speech engine: a relay to Grok Voice (xAI's /v1/tts) behind the tts contract.
# No model and no GPU: every utterance is rendered by xAI with the operator's XAI_API_KEY, at xAI's price.
# Build:
#   docker build engines/grok
#
# This image ships only Python libraries under permissive licences (MIT, BSD, Apache-2.0). Speech it produces is
# subject to xAI's terms of service.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY grok_server.py .

# The release and git revision (release.yml passes both), reported in /health as `image`; empty for a local build.
ARG ECHO_VERSION=
ARG ECHO_REVISION=
ENV ECHO_VERSION=${ECHO_VERSION} \
    ECHO_REVISION=${ECHO_REVISION} \
    GROK_DATA_DIR=/data

EXPOSE 8031

CMD ["uvicorn", "grok_server:app", "--host", "0.0.0.0", "--port", "8031"]
