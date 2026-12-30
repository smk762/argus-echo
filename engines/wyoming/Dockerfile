# syntax=docker/dockerfile:1
# argus-echo's Wyoming bridges: speak the Wyoming protocol (Home Assistant's voice
# pipeline, argus-mask's wyoming:// URLs) and forward each request to an engine:
# tts_bridge.py to POST /synthesise/stream, asr_bridge.py to POST /transcribe.
# One image, two commands. CPU only, no torch. Build from the repo root:
#   docker build -f engines/wyoming/Dockerfile engines/wyoming
#
# Python 3.13 removed the stdlib `audioop` that wyoming resamples with; requirements.txt installs the audioop-lts
# backport (the same C code), so wyoming doesn't fall back to its slower pure-Python copy.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY declared.py tts_bridge.py asr_bridge.py ./

# Never root: the server runs as echo (uid/gid 1000). The suite file's group (8120) comes from compose's group_add.
RUN groupadd --gid 1000 echo \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/echo --shell /usr/sbin/nologin echo

ENV PYTHONUNBUFFERED=1
# 10200: the TTS bridge (the default command). 10300: the ASR bridge, run with
#   command: ["python", "asr_bridge.py"]
# which forwards to a speech-to-text engine's POST /transcribe (ARGUS_ECHO_WYOMING_ASR_URL).
# Both listen on 127.0.0.1 unless told otherwise, which a published port can't reach. compose.yaml sets
# ARGUS_ECHO_WYOMING_URI=tcp://0.0.0.0:<port>; a container run by hand must too. Wyoming has no authentication, so
# publish the port on loopback (-p 127.0.0.1:...) or firewall it.
EXPOSE 10200 10300

ENV HOME=/home/echo
USER echo

CMD ["python", "tts_bridge.py"]
