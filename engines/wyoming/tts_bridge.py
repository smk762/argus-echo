"""Wyoming TTS bridge → XTTS-contract sidecar (XTTS-v2, Miso or Qwen3-TTS).

Speaks the Wyoming protocol on a TCP port and translates `synthesize` requests
into calls to a TTS sidecar's streaming endpoint (`POST /synthesise/stream`,
raw mono float32 PCM, 24 kHz on XTTS and Miso). The float samples are converted to signed 16-bit
and re-emitted as Wyoming AudioChunks so Home Assistant can consume them as a
normal `tts` engine.

The bridge is engine-agnostic: it targets whatever sidecar ``TTS_URL`` (or the
legacy ``XTTS_URL``) points at, and the advertised program name/attribution are
configurable, so one module powers the `wyoming-xtts`, `wyoming-miso` and `wyoming-qwen`
services. Every engine streams float32 PCM; the rate is read from X-Sample-Rate.
``TTS_TOKEN``, when set, is sent as the synthesis request's bearer token: Grok
needs one for any voice, the other engines for a clone with an ``owner``.

Voices advertised in the Wyoming `info` response:
  * one built-in studio speaker (``XTTS_DEFAULT_SPEAKER``)
  * every stored clone from ``GET /clones`` as ``clone:<companion_id>``, except an owned one when no token is sent
    (the engine would refuse to speak in it)

When HA selects a ``clone:<id>`` voice the bridge sends ``voice_clone_id`` to
the sidecar; any other voice name is forwarded as a built-in ``speaker``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
from functools import partial
from typing import Any

import httpx
import numpy as np
from argus_cortex.net import plaintext_credential_host
from declared import API_TOKEN, serves_only_this_host
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

# Engine identity (advertised to Home Assistant). Defaults describe XTTS; the
# compose wyoming-miso service overrides them via env.
PROGRAM_NAME = os.getenv("WYOMING_TTS_PROGRAM_NAME", "xtts").strip() or "xtts"
PROGRAM_DESC = os.getenv("WYOMING_TTS_PROGRAM_DESC", "XTTS-v2 (zero-shot voice cloning + streaming)")
ATTRIBUTION_NAME = os.getenv("WYOMING_TTS_ATTRIBUTION_NAME", "Coqui XTTS-v2")
ATTRIBUTION_URL = os.getenv("WYOMING_TTS_ATTRIBUTION_URL", "https://github.com/coqui-ai/TTS")

_LOGGER = logging.getLogger(f"wyoming_{PROGRAM_NAME}")

# Upstream sidecar URL. Prefer the engine-neutral TTS_URL; fall back to the
# legacy XTTS_URL for back-compat with the original wyoming-xtts config.
XTTS_URL = (os.getenv("TTS_URL") or os.getenv("XTTS_URL") or "http://xtts:8031").rstrip("/")
# Bearer token for the engine's synthesis route: one of its consumers' ARGUS_ECHO_CLONE_TOKENS tokens (Grok asks for one
# always, the other engines for a clone that consumer owns), or ARGUS_ECHO_API_TOKEN when set. Unset: no header is sent.
TTS_TOKEN = (os.getenv("TTS_TOKEN") or API_TOKEN.get() or "").strip()
DEFAULT_SPEAKER = os.getenv("XTTS_DEFAULT_SPEAKER", "Claribel Dervla")
DEFAULT_VOICE = os.getenv("WYOMING_TTS_DEFAULT_VOICE", "").strip()
DEFAULT_LANGUAGE = os.getenv("WYOMING_TTS_LANGUAGE", "en").strip() or "en"
REQUEST_TIMEOUT = float(os.getenv("WYOMING_TTS_TIMEOUT", "300"))
# Advertise all built-in studio speakers (off by default — fetching them wakes
# the XTTS GPU; clones + the default speaker are always advertised regardless).
LIST_SPEAKERS = os.getenv("WYOMING_TTS_LIST_SPEAKERS", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# XTTS native stream output is 24 kHz mono float32; Wyoming wants signed 16-bit.
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
CHANNELS = 1

# Languages advertised per voice: WYOMING_TTS_LANGUAGES (comma-separated) when set,
# else the engine's own list from GET /health `languages`, else (an engine from before
# /health listed them, or one that can't be reached yet) XTTS-v2's.
_XTTS_LANGS = [
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh-cn",
    "ja",
    "hu",
    "ko",
    "hi",
]
_ENV_LANGS = [code.strip() for code in os.getenv("WYOMING_TTS_LANGUAGES", "").split(",") if code.strip()]
SUPPORTED_LANGS = _ENV_LANGS or _XTTS_LANGS
# The last list the engine's /health gave; kept when a later read fails (a 503 while loading).
_HEALTH_LANGS: list[str] = []
# Seconds to wait for /health when Describe reads the languages (it loads no model, so 2 s is ample).
_LANGUAGE_TIMEOUT = 2.0


def _attribution() -> Attribution:
    return Attribution(name=ATTRIBUTION_NAME, url=ATTRIBUTION_URL)


def _voice(name: str, description: str, languages: list[str] | None = None) -> TtsVoice:
    return TtsVoice(
        name=name,
        description=description,
        attribution=_attribution(),
        installed=True,
        version=None,
        languages=list(SUPPORTED_LANGS if languages is None else languages),
    )


async def _fetch_languages() -> list[str]:
    """The languages to advertise (see SUPPORTED_LANGS). /health loads no model, so
    reading it on every Describe is cheap."""
    if _ENV_LANGS:
        return list(_ENV_LANGS)
    try:
        # Describe waits on this read: a hung sidecar must fall back to the cached list quickly.
        async with httpx.AsyncClient(timeout=_LANGUAGE_TIMEOUT) as client:
            resp = await client.get(f"{XTTS_URL}/health")
            resp.raise_for_status()
            body = resp.json()
    except Exception as exc:  # noqa: BLE001 — loading (503) or down: keep what we had
        _LOGGER.warning("could not read languages from %s/health: %s", XTTS_URL, exc)
        body = None
    languages = body.get("languages") if isinstance(body, dict) else None
    if isinstance(languages, list) and languages and all(isinstance(c, str) and c.strip() for c in languages):
        _HEALTH_LANGS[:] = [c.strip() for c in languages]
    return list(_HEALTH_LANGS or SUPPORTED_LANGS)


# companion_id → full S3 key (the value XTTS expects as `voice_clone_id`, e.g.
# "voice_clones/<id>/prompt.pt"). Populated whenever we list clones; used to
# resolve the key at synth time even across connections.
_CLONE_KEYS: dict[str, str] = {}
# Built-in studio speaker names, cached once (the list is static; fetching it
# wakes the XTTS GPU, so we only do it when WYOMING_TTS_LIST_SPEAKERS is set).
_SPEAKER_CACHE: list[str] = []
_SPEAKER_LOCK = asyncio.Lock()

# What the sidecars accept as a companion_id, and the one key layout a clone's
# prompt lives under. A voice name comes from the Wyoming client, so nothing
# outside these (or the keys the sidecar itself listed) is forwarded as a key.
_COMPANION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CLONE_KEY_RE = re.compile(r"voice_clones/[A-Za-z0-9_-]{1,64}/prompt\.pt")


async def _fetch_clones() -> list[dict]:
    """List stored clones from XTTS. Cheap (S3 metadata) — safe on every Describe."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{XTTS_URL}/clones")
            resp.raise_for_status()
            clones = resp.json().get("clones", []) or []
            if not isinstance(clones, list):
                raise TypeError(f"clones is a {type(clones).__name__}, not a list")
    except Exception as exc:  # noqa: BLE001 — degrade gracefully if XTTS is down
        _LOGGER.warning("could not fetch clones from %s: %s", XTTS_URL, exc)
        return []

    # A successful listing is the whole truth: replace the map, so a clone
    # deleted on the sidecar stops resolving here too. (A failed fetch returned
    # above and leaves the last known map in place.)
    listed: list[dict] = []
    fresh: dict[str, str] = {}
    for clone in clones:
        if not isinstance(clone, dict):
            continue
        cid = clone.get("companion_id")
        key = clone.get("voice_clone_id")
        if not isinstance(cid, str) or not isinstance(key, str):
            continue
        cid, key = cid.strip(), key.strip()
        if cid and key:
            fresh[cid] = key
            listed.append(clone)
    _CLONE_KEYS.clear()
    _CLONE_KEYS.update(fresh)
    return listed


async def _fetch_speakers() -> list[str]:
    """Enumerate built-in studio speakers (cached). Wakes the XTTS GPU once."""
    if _SPEAKER_CACHE:
        return _SPEAKER_CACHE
    # One fill at a time: several Describe events at startup would otherwise all
    # see the empty cache, all fetch, and each append the same names.
    async with _SPEAKER_LOCK:
        if _SPEAKER_CACHE:
            return _SPEAKER_CACHE
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(f"{XTTS_URL}/speakers")
                resp.raise_for_status()
                names = [s.get("name") for s in resp.json().get("speakers", []) if s.get("name")]
        except Exception as exc:  # noqa: BLE001 — model may still be loading
            _LOGGER.warning("could not fetch speakers from %s: %s", XTTS_URL, exc)
            return []
        _SPEAKER_CACHE[:] = names
        return names


def _clone_key(companion_id: str) -> str:
    """Resolve an advertised clone id to the full S3 key XTTS loads it from.

    XTTS up to 0.4.0 takes only that key (``voice_clones/<companion_id>/prompt.pt``)
    and answers the bare id with a 422; later versions take both. Prefer the key learned from ``/clones``; fall back to
    the well-known layout when we have not listed clones on this connection.

    The id comes from the Wyoming client. A full key is taken only if the
    sidecar listed it or it is exactly ``voice_clones/<id>/prompt.pt``, and a
    bare id only if it is a valid companion_id; anything else is a ValueError,
    so a client can't point the sidecar at an arbitrary object in the bucket.
    """
    cid = companion_id.strip()
    if cid in _CLONE_KEYS:
        return _CLONE_KEYS[cid]
    if "/" in cid:  # already a full key
        if cid in _CLONE_KEYS.values() or _CLONE_KEY_RE.fullmatch(cid):
            return cid
        raise ValueError(f"not a clone key: {cid!r}")
    if not _COMPANION_ID_RE.fullmatch(cid):
        raise ValueError(f"not a clone id: {cid!r}")
    return f"voice_clones/{cid}/prompt.pt"


async def _build_info() -> Info:
    names: list[str] = await _fetch_speakers() if LIST_SPEAKERS else []
    if DEFAULT_SPEAKER not in names:
        names = [DEFAULT_SPEAKER, *names]

    languages = await _fetch_languages()
    voices: list[TtsVoice] = [_voice(name, f"{ATTRIBUTION_NAME} studio speaker ({name})", languages) for name in names]
    has_token = bool(_auth_headers())
    for clone in await _fetch_clones():
        cid = (clone.get("companion_id") or "").strip()
        if not cid:
            continue
        if clone.get("owner") and not has_token:
            _LOGGER.info("not offering clone:%s: it has an owner, and no TTS_TOKEN is sent to the engine", cid)
            continue
        label = clone.get("name") or cid
        voices.append(_voice(f"clone:{cid}", f"Cloned voice: {label}", languages))

    return Info(
        tts=[
            TtsProgram(
                name=PROGRAM_NAME,
                description=PROGRAM_DESC,
                attribution=_attribution(),
                installed=True,
                version=None,
                voices=voices,
                supports_synthesize_streaming=False,
            )
        ]
    )


def _float_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


class XttsEventHandler(AsyncEventHandler):
    """Handles one Wyoming client connection."""

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            info = await _build_info()
            await self.write_event(info.event())
            return True

        if Synthesize.is_type(event.type):
            await self._synthesize(Synthesize.from_event(event))
            return True

        return True

    def _resolve_payload(self, synth: Synthesize) -> dict[str, Any]:
        voice_name: str | None = None
        language = DEFAULT_LANGUAGE
        if synth.voice is not None:
            voice_name = synth.voice.name
            if synth.voice.language:
                language = synth.voice.language
        voice_name = (voice_name or "").strip() or DEFAULT_VOICE or DEFAULT_SPEAKER

        payload: dict[str, Any] = {"text": synth.text.strip(), "language": language}
        if voice_name.startswith("clone:"):
            payload["voice_clone_id"] = _clone_key(voice_name.split(":", 1)[1])
        else:
            payload["speaker"] = voice_name
        return payload

    async def _synthesize(self, synth: Synthesize) -> None:
        if not (synth.text or "").strip():
            # Nothing to say: still an (empty) clip, since a client waits for AudioStop to end the synthesis.
            await self.write_event(AudioStart(rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=CHANNELS).event())
            await self.write_event(AudioStop(timestamp=0).event())
            return

        voice = (synth.voice.name if synth.voice is not None else None) or DEFAULT_VOICE or DEFAULT_SPEAKER
        cid = voice.strip().split(":", 1)[1].strip() if voice.strip().startswith("clone:") else None
        if cid and "/" not in cid and cid not in _CLONE_KEYS:
            # Not listed since this process started (a Synthesize with no Describe before it): learn the engine's
            # own key before falling back to the voice_clones/<id>/prompt.pt layout, which Grok's ids don't use.
            # The listing is only a hint: whatever goes wrong with it, this Synthesize is still answered below.
            try:
                await _fetch_clones()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("could not learn the engine's clone keys: %s", exc)

        try:
            payload = self._resolve_payload(synth)
        except ValueError as exc:
            # A voice we won't forward: answer with an empty clip, not a dead connection.
            _LOGGER.error("synthesis refused: %s", exc)
            await self.write_event(AudioStart(rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=CHANNELS).event())
            await self.write_event(AudioStop(timestamp=0).event())
            return
        _LOGGER.debug("synthesize: %s", {k: v for k, v in payload.items() if k != "text"})

        # AudioStart waits for the response headers: the stream's X-Sample-Rate is the
        # engine's (24 kHz on XTTS and Miso, the model's rate on Qwen).
        rate: int | None = None
        leftover = b""
        timestamp = 0
        try:
            async with (
                httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client,
                client.stream("POST", f"{XTTS_URL}/synthesise/stream", json=payload, headers=_auth_headers()) as resp,
            ):
                resp.raise_for_status()
                rate = _stream_rate(resp.headers)
                await self.write_event(AudioStart(rate=rate, width=SAMPLE_WIDTH, channels=CHANNELS).event())
                async for raw in resp.aiter_bytes():
                    if not raw:
                        continue
                    buf = leftover + raw
                    # float32 = 4 bytes; keep any trailing partial sample.
                    usable = len(buf) - (len(buf) % 4)
                    leftover = buf[usable:]
                    if usable == 0:
                        continue
                    f32 = np.frombuffer(buf[:usable], dtype="<f4")
                    chunk = AudioChunk(
                        rate=rate,
                        width=SAMPLE_WIDTH,
                        channels=CHANNELS,
                        audio=_float_to_pcm16(f32),
                        timestamp=timestamp,
                    )
                    await self.write_event(chunk.event())
                    timestamp += chunk.milliseconds
        except Exception as exc:  # noqa: BLE001 — always close the stream cleanly
            _LOGGER.error("synthesis failed: %s", exc)
        finally:
            if rate is None:  # failed before the headers: still answer with an (empty) clip
                await self.write_event(AudioStart(rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=CHANNELS).event())
            await self.write_event(AudioStop(timestamp=timestamp).event())


_token_refusal_logged = False


def _auth_headers() -> dict[str, str]:
    """The synthesis request's ``Authorization`` header, or nothing. The token never crosses plain http to a host that
    is neither loopback nor in ``ARGUS_PLAIN_HTTP_KEY_HOSTS`` (argus-cortex's rule): the engine then answers 401 (Grok) or 422 (an owned clone)."""
    global _token_refusal_logged
    if not TTS_TOKEN:
        return {}
    if host := plaintext_credential_host(XTTS_URL):
        if not _token_refusal_logged:
            _token_refusal_logged = True
            # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure -- names the variable and the host; the token is never an argument
            _LOGGER.error(
                "not sending TTS_TOKEN to %s over plain http; use https, or add the host to ARGUS_PLAIN_HTTP_KEY_HOSTS",
                host,
            )
        return {}
    return {"Authorization": f"Bearer {TTS_TOKEN}"}


def _stream_rate(headers: Any) -> int:
    """The stream's sample rate from ``X-Sample-Rate``; 24 kHz if absent or unusable."""
    try:
        rate = int(headers.get("x-sample-rate") or SAMPLE_RATE)
    except (TypeError, ValueError):
        return SAMPLE_RATE
    return rate if 8000 <= rate <= 192000 else SAMPLE_RATE


def _token_for(uri: str) -> str:
    """The token to use when listening on ``uri``. Wyoming has no authentication, so whoever reaches the port spends
    it: the suite's caller token, which this bridge was not given but found, is only for a port no other host reaches."""
    if os.getenv("TTS_TOKEN") or not TTS_TOKEN or serves_only_this_host(uri):
        return TTS_TOKEN
    _LOGGER.warning(
        "not sending %s to the engine: this bridge has no authentication and %s may be reached from other hosts. "
        "Set TTS_TOKEN to give the bridge a token, or listen on 127.0.0.1",
        API_TOKEN.name,
        uri,
    )
    return ""


async def main() -> None:
    global TTS_TOKEN
    parser = argparse.ArgumentParser(description=f"Wyoming TTS bridge for {PROGRAM_NAME}")
    parser.add_argument("--uri", default=os.getenv("WYOMING_URI", "tcp://0.0.0.0:10200"))
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    _LOGGER.info("Wyoming %s bridge listening on %s → %s", PROGRAM_NAME, args.uri, XTTS_URL)

    TTS_TOKEN = _token_for(args.uri)
    server = AsyncServer.from_uri(args.uri)
    await server.run(partial(XttsEventHandler))


if __name__ == "__main__":
    asyncio.run(main())
