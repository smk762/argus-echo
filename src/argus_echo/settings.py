"""Every variable argus-echo's ``.env`` may set, declared once (cortex ADR-0010). ``.env.example`` is generated from
:data:`SETTINGS`, and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_echo.settings:SETTINGS

compose.yaml reads ``.env`` and gives each engine its variables, so these are the host's names, and a default here is
compose's (tests/test_settings.py compares the two). No engine imports this module: an engine declares the variables
it reads in its own ``engines/<engine>/declared.py``, and the same test holds the shared ones to this list.

Echo's own variables are named ``ARGUS_ECHO_<NAME>``, with the names they had before still read: who may call
an engine, clone consent (the "Access" section), Whisper's settings, whose old name is ``WHISPER_*`` here and
``STT_*`` in the engine, Grok's, XTTS's, and Qwen's, whose old name is ``QWEN_*`` here and ``TTS_*`` in the engine.
The Wyoming bridges' are done too: one name per bridge here, and one per kind of bridge in the container
(``..._WYOMING_TTS_*``, ``..._WYOMING_ASR_*``). So are Miso's.
What keeps its name for good:

* third-party names (``HF_*``, ``S3_*``, ``XAI_API_KEY``, ``NVIDIA_VISIBLE_DEVICES``, ``COMPOSE_*``);
* cortex's (``ARGUS_ADMIN_TOKEN``, ``ARGUS_GPU_*``, ``ARGUS_PLAIN_HTTP_KEY_HOSTS``);
* what only compose reads (``ECHO_BIND``, ``WYOMING_BIND``, ``ECHO_TAG``, ``ECHO_GPU_TENANT``, the ports, ``GROK_DATA_DIR``,
  ``MISO_DATA_DIR``, ``MISO_NO_CUDA_GRAPH``, ``XTTS_CHECKPOINT_ROOT``, ``QWEN_CHECKPOINT_ROOT``, ``QWEN_TAG``,
  ``ARGUS_SUITE_DIR``), and ``QWEN_MODEL_SIZE``, which names what the image was built with;
* ``MISO_TTS_TOKENIZER`` and ``MISO_TTS_TOKENIZER_REVISION``, which upstream's ``generator.py`` reads.
"""

from __future__ import annotations

from typing import Any

from argus_cortex.settings import Setting, service_env

_COMPOSE = "Compose: which engines run, and where"
_ACCESS = "Access: who may call an engine"
_ADMIN = "Admin"
_BROKER = "GPU broker (argus-iris)"
_STORAGE = "Storage (S3 / MinIO): one endpoint, one bucket per engine"
_MISO = "Miso"
_XTTS = "XTTS-v2"
_QWEN = "Qwen3-TTS"
_WYOMING = "Wyoming bridges"
_WHISPER = "Whisper (speech to text)"
_GROK = "Grok Voice (hosted by xAI; docs/grok.md)"


def _own(name: str, help: str, old: str, *, secret: bool = False) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", name), help, aliases=(old,), secret=secret, section=_ACCESS)


def _miso(name: str, help: str, default: str | None = None, **more: Any) -> Setting:  # noqa: A002
    return Setting(
        service_env("echo", f"MISO_{name}"), help, default=default, aliases=(f"MISO_{name}",), section=_MISO, **more
    )


def _xtts(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"XTTS_{name}"), help, default=default, aliases=(f"XTTS_{name}",), section=_XTTS)


def _qwen(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(service_env("echo", f"QWEN_{name}"), help, default=default, aliases=(f"QWEN_{name}",), section=_QWEN)


def _whisper(name: str, help: str, default: str) -> Setting:  # noqa: A002 - Setting's own field name
    return Setting(
        service_env("echo", f"WHISPER_{name}"), help, default=default, aliases=(f"WHISPER_{name}",), section=_WHISPER
    )


def _port(name: str, default: str, what: str) -> Setting:
    return Setting(name, f"Host port of {what}.", default=default, section=_COMPOSE)


def _wyoming(name: str, help: str, default: str | None = None, **more: Any) -> Setting:  # noqa: A002
    return Setting(
        service_env("echo", f"WYOMING_{name}"),
        help,
        default=default,
        aliases=(f"WYOMING_{name}",),
        section=_WYOMING,
        **more,
    )


def _engine_url(engine: str, default: str, suite: str) -> Setting:
    return _wyoming(
        f"{engine}_ENGINE_URL",
        f"The engine this bridge forwards to. Unset: {suite} when this file or the shell sets it, else the engine in\n"
        "this compose project.",
        example=default,
    )


def _bridge_token(engine: str, help: str) -> Setting:  # noqa: A002
    return _wyoming(f"{engine}_TOKEN", help, secret=True)


def _bridge_plain_http(engine: str, host: str) -> Setting:
    return _wyoming(
        f"{engine}_PLAIN_HTTP_HOSTS",
        f"Hosts this bridge may send its token to over plain http (host or host:port, comma-separated), e.g. {host} on\n"
        "an isolated compose network. Empty: https or loopback only.",
        default="",
    )


# ── Compose ──────────────────────────────────────────────────────────
_COMPOSE_SETTINGS = (
    Setting(
        "COMPOSE_PROFILES",
        "The engines this host runs, as compose profiles: miso, xtts, qwen, whisper, grok, wyoming-xtts, wyoming-miso,\n"
        "wyoming-qwen, wyoming-grok, wyoming-whisper. With it set, `docker compose up -d` and `make launch` start them;\n"
        'empty, compose starts nothing ("no service selected") unless a --profile or `make launch ENGINES="xtts qwen"`\n'
        "names them.",
        example="xtts,qwen",
        section=_COMPOSE,
    ),
    Setting(
        "ECHO_BIND",
        "Engine ports are published as ECHO_BIND:<port>. 127.0.0.1 keeps the engines on this machine; 0.0.0.0 or a LAN\n"
        "address serves other machines, and then synthesis and STT need ARGUS_ECHO_API_TOKEN (or, on Miso/XTTS/Qwen, a\n"
        "consumer's ARGUS_ECHO_CLONE_TOKENS bearer). GET /clones is never authenticated, so reach an engine from another\n"
        "machine through an https front, never plain http. See docs/api.md#security.",
        default="127.0.0.1",
        section=_COMPOSE,
    ),
    Setting(
        "WYOMING_BIND",
        "Wyoming ports publish on WYOMING_BIND:<port>, not ECHO_BIND: widening ECHO_BIND must not expose an\n"
        "unauthenticated bridge that can spend a clone or caller token. 127.0.0.1 keeps the bridges on this machine.",
        default="127.0.0.1",
        section=_COMPOSE,
    ),
    _port("MISO_PORT", "8140", "Miso"),
    _port("XTTS_PORT", "8141", "XTTS-v2"),
    _port("QWEN_PORT", "8142", "Qwen3-TTS"),
    _port("WHISPER_PORT", "8144", "Whisper"),
    _port("GROK_PORT", "8145", "Grok"),
    _port("WYOMING_XTTS_PORT", "10240", "the XTTS bridge"),
    _port("WYOMING_MISO_PORT", "10241", "the Miso bridge"),
    _port("WYOMING_QWEN_PORT", "10242", "the Qwen bridge"),
    _port("WYOMING_WHISPER_PORT", "10243", "the Whisper bridge"),
    _port("WYOMING_GROK_PORT", "10244", "the Grok bridge"),
    Setting(
        "ECHO_TAG",
        "Image tag compose pulls or builds: `local` builds from source; a release tag pulls\n"
        "ghcr.io/smk762/argus-echo-*.",
        default="local",
        section=_COMPOSE,
    ),
    Setting("NVIDIA_VISIBLE_DEVICES", "The GPUs the engines may use.", default="all", section=_COMPOSE),
    Setting(
        "COMPOSE_FILE",
        "Values every Argus service on a host shares (ARGUS_GPU_BROKER_URL, ARGUS_GPU_BROKER_TOKEN, ARGUS_ADMIN_TOKEN,\n"
        "HF_TOKEN, the S3_* credentials) can be written once in the suite file, /etc/argus/suite.env (root-owned, group\n"
        "argus = gid 8120, mode 640; `python -m argus_cortex.settings --container` prints the steps), instead of here.\n"
        "Every engine mounts /etc/argus read-only and reads the file for whatever this file leaves empty; a value set\n"
        "here wins. To keep the file in another directory, add compose.suite.yaml and set ARGUS_SUITE_DIR.",
        example="compose.yaml:compose.suite.yaml",
        section=_COMPOSE,
    ),
    Setting(
        "ARGUS_SUITE_DIR",
        "Host directory that holds suite.env, read by compose.suite.yaml.",
        example="/etc/argus",
        section=_COMPOSE,
    ),
)

# ── Access ───────────────────────────────────────────────────────────
API_TOKEN = _own(
    "API_TOKEN",
    "Optional bearer for synthesis, /analyze-clips and STT writes. Unset: open on a loopback bind (the compose\n"
    "default), except that an owned clone still needs its owner's ARGUS_ECHO_CLONE_TOKENS bearer. Required when\n"
    "ECHO_BIND is not loopback. Once set, required on loopback too. Generate with `openssl rand -hex 32`.",
    "ECHO_API_TOKEN",
    secret=True,
)
CLONE_TOKENS = _own(
    "CLONE_TOKENS",
    "POST /clone-voice, POST /clones/import, GET /clones/<id>/download and DELETE /clones/<id> on every TTS engine, and\n"
    "Grok's synthesis (it spends your xAI credit), need `Authorization: Bearer <token>` with a token named here, so the\n"
    "engine knows who called: it logs the consumer's name (never the token) and records it as the clone's `owner`.\n"
    "Comma- or space-separated consumer:token pairs (argus-mask:<token>,agent-composer:<token>); a name is lower case\n"
    "(a-z, 0-9, . _ -), a token 16+ characters (`openssl rand -hex 32`), one token per consumer (two while you rotate).\n"
    "None configured: the routes answer 503. Don't reuse ARGUS_ADMIN_TOKEN: it doesn't open them.",
    "ECHO_CLONE_TOKENS",
    secret=True,
)
CLONE_INSECURE = _own(
    "CLONE_INSECURE",
    "Only 1, true or yes opens the clone routes while ARGUS_ECHO_CLONE_TOKENS is empty. Local development only: it\n"
    "counts only while UVICORN_HOST and ARGUS_PUBLISHED_BIND are loopback, so compose doesn't pass it. Clones made then\n"
    "have no owner. A configured token wins over it.",
    "ECHO_CLONE_INSECURE",
)
SYNTHESIS_INSECURE = _own(
    "GROK_SYNTHESIS_INSECURE",
    "The same opt-out for Grok's synthesis, which ARGUS_ECHO_CLONE_INSECURE never opens: each call is billed by xAI.\n"
    "Also not passed by compose.",
    "GROK_SYNTHESIS_INSECURE",
)
REQUIRE_CONSENT = _own(
    "REQUIRE_CONSENT",
    "/clone-voice accepts consent_id (the record argus-mask wrote) and stores it with the clone. Unset: a clone\n"
    "without one still succeeds. 1, true or yes refuses a clone, or an imported archive, that\n"
    "names none.",
    "ECHO_REQUIRE_CONSENT",
)

# ── Admin, broker ────────────────────────────────────────────────────
_SHARED_SETTINGS = (
    Setting(
        "ARGUS_ADMIN_TOKEN",
        "Bearer token for /admin/* on every engine (argus-iris sends it). Leave the line commented to let the suite file\n"
        "supply it. A blank ARGUS_ADMIN_TOKEN= is not a token: unset or blank, /admin/* answers 503. Generate one with\n"
        "`openssl rand -hex 32`. There is no opt-out under compose: ARGUS_ADMIN_INSECURE=1 opens /admin/* only for a\n"
        "server started by hand on loopback (UVICORN_HOST=127.0.0.1) with ARGUS_PUBLISHED_BIND=127.0.0.1, never in a\n"
        "container. See docs/api.md#security.",
        secret=True,
        section=_ADMIN,
    ),
    Setting(
        "ARGUS_GPU_BROKER_URL",
        "Set the broker's URL and each GPU engine registers gpu-tenant.yaml with it at startup, renews it every 5\n"
        "minutes and signs off when it stops; iris finds the container through its node agent and calls /admin/* with\n"
        "ARGUS_ADMIN_TOKEN, which the engine hands it when registering. Every engine registered with one broker must use\n"
        "the same ARGUS_ADMIN_TOKEN (they register as one tenant, argus-echo). Empty: no registration. A broker that is\n"
        "down never stops an engine from starting. The broker holds that token, so it can unload every engine's models:\n"
        "trust it as you trust whoever holds ARGUS_ADMIN_TOKEN, and give an https URL. Over plain http to a host that is\n"
        "not loopback a GPU engine sends no token (argus-cortex's rule): with a broker token set the broker counts as\n"
        "unreachable and ARGUS_GPU_BROKER_FALLBACK (default lease) is used; with only the admin token, the engine\n"
        "registers without it, so the broker can't unload its models.",
        default="",
        section=_BROKER,
    ),
    Setting(
        "ARGUS_GPU_BROKER_TOKEN",
        "The broker's bearer token (its ARGUS_GPU_BROKER_TOKEN), when it sets one.",
        secret=True,
        section=_BROKER,
    ),
    Setting(
        "ARGUS_PLAIN_HTTP_KEY_HOSTS",
        "Hosts Miso may send a token to over plain http (comma-separated host or host:port): the broker's, or\n"
        "ARGUS_ECHO_MISO_STT_URL's. Compose passes it to Miso only; for another engine, set it in the suite file.",
        section=_BROKER,
    ),
    Setting(
        "ECHO_GPU_TENANT",
        "Host path of the manifest mounted at /app/gpu-tenant.yaml; point it at a deployment's own copy to change a\n"
        "figure.",
        default="./gpu-tenant.yaml",
        section=_BROKER,
    ),
)


# ── Storage ──────────────────────────────────────────────────────────
def _s3(engine: str) -> tuple[Setting, ...]:
    bucket = f"voice-{engine.lower()}"
    return (
        Setting(f"{engine}_S3_BUCKET", f"{engine.capitalize()}'s bucket.", default=bucket, section=_STORAGE),
        Setting(
            f"{engine}_S3_PUBLIC_URL",
            f"The base clients fetch {engine}'s audio from, e.g. http://minio.lan:9000/{bucket}.",
            default="",
            section=_STORAGE,
        ),
    )


_STORAGE_SETTINGS = (
    Setting(
        "S3_ENDPOINT_URL",
        "The endpoint every engine stores to. Each has its own bucket, because clones share key names but not formats.\n"
        "Create the buckets first.",
        default="",
        section=_STORAGE,
    ),
    Setting("S3_ACCESS_KEY_ID", "Its access key.", secret=True, section=_STORAGE),
    Setting("S3_SECRET_ACCESS_KEY", "Its secret key.", secret=True, section=_STORAGE),
    *_s3("MISO"),
    *_s3("XTTS"),
    *_s3("QWEN"),
)

# ── Miso ─────────────────────────────────────────────────────────────
_MISO_SETTINGS = (
    Setting("HF_TOKEN", "Hugging Face token for the checkpoint download.", secret=True, section=_MISO),
    Setting(
        "HF_HOME",
        "Hugging Face cache on the host; point at an existing one to reuse a downloaded checkpoint.",
        default="./cache/huggingface",
        section=_MISO,
    ),
    _miso("MODEL", "Hugging Face repo or path of the model.", default="MisoLabs/MisoTTS"),
    Setting("MISO_TTS_TOKENIZER", "The text tokenizer's repo.", default="unsloth/Llama-3.2-1B", section=_MISO),
    Setting(
        "MISO_TTS_TOKENIZER_REVISION",
        "Hub commit for the default tokenizer. Override together with MISO_TTS_TOKENIZER when you point at another repo.",
        default="9535bd9b1d1dea6acafbdc4813b728796aeb28da",
        section=_MISO,
    ),
    _miso("PRELOAD", "1 loads the model at startup.", default="0"),
    _miso(
        "STORAGE_BACKEND",
        "local: files under MISO_DATA_DIR, served by Miso at /media/{key}; s3: the bucket above.",
        default="local",
    ),
    Setting("MISO_DATA_DIR", "Host directory of the local backend's files.", default="./data/miso", section=_MISO),
    _miso(
        "PUBLIC_URL",
        "Base of the audio_url Miso returns with the local backend: the URL clients use. Unset, compose uses\n"
        "http://localhost:$MISO_PORT, which only a client on this host can fetch: with ECHO_BIND off loopback, set it to\n"
        "the address other machines reach Miso on.",
        example="http://<this-host>:8140",
    ),
    _miso("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU.", default="300"),
    _miso("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM.", default="0"),
    Setting(
        "MISO_NO_CUDA_GRAPH",
        "1 turns CUDA graphs off: with them, Mimi's streaming decoder cuts every streamed utterance short.",
        default="1",
        section=_MISO,
    ),
    _miso(
        "STT_URL",
        "Speech-to-text engine that transcribes /clone-voice clips sent without reference_text, e.g.\n"
        "http://whisper:8031 (the whisper profile). Empty or `off`: no transcription. The suite-wide ARGUS_WHISPER_URL\n"
        "is not used; set this (or the oldest name, MISO_WHISPER_URL) to opt in.",
    ),
    _miso(
        "STT_TOKEN",
        "Bearer for ARGUS_ECHO_MISO_STT_URL. Unset: none is sent, not even ARGUS_ECHO_API_TOKEN.",
        secret=True,
    ),
    _miso("STT_TIMEOUT_S", "Seconds to wait for that transcript.", default="60"),
)

# ── XTTS-v2 ──────────────────────────────────────────────────────────
_XTTS_SETTINGS = (
    _xtts("DEVICE", "Torch device.", default="cuda:0"),
    _xtts("PRELOAD", "1 loads the model at startup.", default="0"),
    _xtts("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU.", default="120"),
    _xtts("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM.", default="600"),
    _xtts(
        "CPU_FALLBACK",
        "No room on the GPU (CUDA OOM moving the model there): 1 runs the request on the CPU, 0 answers 503 with\n"
        "Retry-After: ARGUS_ECHO_XTTS_OOM_RETRY_AFTER_S.",
        default="1",
    ),
    _xtts("OOM_RETRY_AFTER_S", "Seconds that Retry-After names.", default="30"),
    Setting(
        "XTTS_CHECKPOINT_ROOT",
        "Host directory of fine-tuned checkpoints (one coqui fine-tune directory each), mounted read-only at\n"
        '/checkpoints; POST /admin/load {"checkpoint": "<name>"} loads one. See docs/xtts.md#fine-tuned-checkpoints.',
        default="./checkpoints/xtts",
        section=_XTTS,
    ),
)

# ── Qwen3-TTS ────────────────────────────────────────────────────────
_QWEN_SETTINGS = (
    Setting(
        "QWEN_MODEL_SIZE",
        "0.6b or 1.7b; also the image build arg (the weights are baked in).",
        default="0.6b",
        section=_QWEN,
    ),
    Setting(
        "QWEN_TAG",
        "The published image bakes 0.6b. For 1.7b, build it here (QWEN_MODEL_SIZE=1.7b, then\n"
        "`docker compose --profile qwen build qwen`) under its own tag, so ECHO_TAG still pulls the published images for\n"
        "the other engines. Empty: ECHO_TAG.",
        section=_QWEN,
    ),
    _qwen("DEVICE", "Torch device.", default="cuda:0"),
    _qwen(
        "LOAD_MODELS",
        "both, custom_voice (built-in speakers only: about half the VRAM, no cloning) or base (cloning only).",
        default="both",
    ),
    _qwen(
        "DEFAULT_SPEAKER",
        "Speaker for a request that names none (e.g. vivian, ryan); empty leaves it to the request.",
        default="",
    ),
    _qwen("PRELOAD", "1 loads the model at startup.", default="0"),
    _qwen("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU.", default="120"),
    _qwen("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM.", default="600"),
    Setting(
        "QWEN_CHECKPOINT_ROOT",
        "Host directory of fine-tuned checkpoints (one Hugging Face model directory each), mounted read-only at\n"
        "/checkpoints as the engine's TTS_CHECKPOINT_ROOT. See docs/qwen.md#fine-tuned-checkpoints.",
        default="./checkpoints/qwen",
        section=_QWEN,
    ),
)

# ── Wyoming bridges ──────────────────────────────────────────────────
_OWNED = (
    "An owned clone speaks only for its owner, so a bridge that offers one needs the owner's ARGUS_ECHO_CLONE_TOKENS\n"
    "token here. Unset: no token is sent. Compose does not fall back to ARGUS_ECHO_API_TOKEN. Wyoming has no\n"
    "authentication: whoever reaches a bridge that holds a token can speak in that consumer's clones."
)
_WYOMING_SETTINGS = (
    _engine_url("XTTS", "http://xtts:8031", "ARGUS_XTTS_URL"),
    _bridge_token("XTTS", _OWNED),
    _bridge_plain_http("XTTS", "xtts:8031"),
    _engine_url("MISO", "http://miso:8031", "ARGUS_MISO_URL"),
    _bridge_token("MISO", _OWNED),
    _bridge_plain_http("MISO", "miso:8031"),
    _engine_url("QWEN", "http://qwen:8031", "ARGUS_TTS_URL"),
    _bridge_token("QWEN", _OWNED),
    _bridge_plain_http("QWEN", "qwen:8031"),
    _wyoming("QWEN_SPEAKER", "Qwen built-in speaker the bridge uses when Home Assistant names none.", default="ryan"),
    _engine_url("GROK", "http://grok:8031", "ARGUS_GROK_URL"),
    _bridge_token(
        "GROK",
        "Grok's synthesis needs a consumer's token: add a pair such as wyoming:<token> to ARGUS_ECHO_CLONE_TOKENS and give\n"
        "the bridge that token here. Unset: every utterance is refused.",
    ),
    _bridge_plain_http("GROK", "grok:8031"),
    _wyoming("GROK_SPEAKER", "Grok voice the bridge uses when Home Assistant names none.", default="eve"),
    _engine_url("WHISPER", "http://whisper:8031", "ARGUS_WHISPER_URL"),
    _wyoming("WHISPER_LANGUAGE", "Blank: the language Home Assistant sends, else detect.", default=""),
    _wyoming("WHISPER_TIMEOUT", "Seconds to wait for a transcript.", default="120"),
    _bridge_token(
        "WHISPER",
        "Optional bearer the ASR bridge sends to whisper. Unset: no token is sent. Compose does not fall back to\n"
        "ARGUS_ECHO_API_TOKEN.",
    ),
    _bridge_plain_http("WHISPER", "whisper:8031"),
)

# ── Whisper ──────────────────────────────────────────────────────────
_WHISPER_SETTINGS = (
    _whisper("DEVICE", "cuda or cpu.", default="cuda"),
    _whisper("PRELOAD", "1 loads the model at startup.", default="0"),
    _whisper("KEEP_ALIVE_GPU", "Idle seconds before the model moves off the GPU.", default="300"),
    _whisper("KEEP_ALIVE_CPU", "Idle seconds it then stays in RAM.", default="600"),
    _whisper("BEAM_SIZE", "Beam search width.", default="5"),
    _whisper("MAX_UPLOAD_MB", "Largest upload.", default="50"),
    _whisper("MAX_SECONDS", "Longest audio in one request.", default="600"),
    _whisper("QUEUE_TIMEOUT_S", "Seconds a request waits for its turn.", default="30"),
    _whisper("STREAM_MAX_SESSIONS", "Live streams at once.", default="4"),
    _whisper(
        "VAD_FILTER",
        "POST /transcriptions: 1 has Silero VAD drop silence before Whisper runs (/transcribe never uses it).",
        default="1",
    ),
    _whisper(
        "AUDIO_URL_ALLOWED_HOSTS",
        "audio_url is fetched only from hosts whose every address is public. List trusted internal hosts (`host` or\n"
        "`host:port`, comma-separated) to allow them anyway, e.g. minio:9000.",
        default="",
    ),
    _whisper("AUDIO_URL_MAX_REDIRECTS", "Redirects followed (each re-checked): 0 = none.", default="0"),
    _whisper("DOWNLOAD_TIMEOUT", "Seconds for the audio_url download.", default="30"),
    _whisper(
        "INPUT_FORMATS",
        "ffmpeg demuxers for audio that isn't WAV/FLAC (never a playlist demuxer such as hls or concat); none = WAV/FLAC\n"
        "only.",
        default="wav,w64,mp3,ogg,flac,webm,matroska,mp4,m4a,aac,aiff,caf,amr,au",
    ),
    _whisper("DECODE_TIMEOUT", "Seconds ffmpeg may take.", default="120"),
)

# ── Grok ─────────────────────────────────────────────────────────────
_GROK_SETTINGS = (
    Setting(
        "XAI_API_KEY",
        "The xAI API key (console.x.ai). Required: without it every synthesis answers 503 and /health is degraded. Every\n"
        "utterance is billed to its team (TTS $15 per 1M characters as of 2026-11). The suite file is a better home for\n"
        "it than this one.",
        secret=True,
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_API_BASE",
        "xAI's API; the key is sent here. Plain http is refused unless the host is loopback or in\n"
        "ARGUS_PLAIN_HTTP_KEY_HOSTS (set that in the suite file: compose passes it to Miso only).",
        default="https://api.x.ai/v1",
        aliases=("GROK_API_BASE",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_DEFAULT_VOICE",
        "Voice for a request that names none.",
        default="eve",
        aliases=("GROK_DEFAULT_VOICE",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_MAX_CHARS",
        "Longest text one request may send (xAI's own cap is 60000): bounds the cost of a single request.",
        default="5000",
        aliases=("GROK_MAX_CHARS",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_DAILY_CHARS",
        "Most characters sent to xAI per UTC day, one total shared by every consumer (not per caller); past it synthesis\n"
        "answers 429 until midnight UTC. The count is kept in GROK_DATA_DIR and survives a restart. 250000 is about $3.75\n"
        "a day. 0 means no limit.",
        default="250000",
        aliases=("GROK_DAILY_CHARS",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_CONCURRENCY",
        "xAI calls in flight at once.",
        default="8",
        aliases=("GROK_CONCURRENCY",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_TEXT_NORMALIZATION",
        "1 asks xAI to speak numbers and abbreviations as words by default.",
        default="0",
        aliases=("GROK_TEXT_NORMALIZATION",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_STREAM_LATENCY",
        "xAI's optimize_streaming_latency for /synthesise/stream: 0 best quality, 2 fastest first audio.",
        default="1",
        aliases=("GROK_STREAM_LATENCY",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_PUBLIC_URL",
        "Base of the audio_url /synthesise returns: the URL clients use to reach this engine. Unset, compose uses\n"
        "http://localhost:$GROK_PORT.",
        example="http://localhost:8145",
        aliases=("GROK_PUBLIC_URL",),
        section=_GROK,
    ),
    Setting(
        "GROK_DATA_DIR",
        "Host directory of the WAVs, the clone records and the day's count.",
        default="./data/grok",
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_MEDIA_TTL_S",
        "Seconds a stored WAV is kept; 0 keeps them. Not 0 with ARGUS_ECHO_GROK_MEDIA_MAX_FILES=0.",
        default="86400",
        aliases=("GROK_MEDIA_TTL_S",),
        section=_GROK,
    ),
    Setting(
        "ARGUS_ECHO_GROK_MEDIA_MAX_FILES",
        "Most WAVs kept, oldest removed first; 0 means no limit. Not 0 with ARGUS_ECHO_GROK_MEDIA_TTL_S=0.",
        default="500",
        aliases=("GROK_MEDIA_MAX_FILES",),
        section=_GROK,
    ),
)

SETTINGS: tuple[Setting, ...] = (
    *_COMPOSE_SETTINGS,
    API_TOKEN,
    CLONE_TOKENS,
    CLONE_INSECURE,
    SYNTHESIS_INSECURE,
    REQUIRE_CONSENT,
    *_SHARED_SETTINGS,
    *_STORAGE_SETTINGS,
    *_MISO_SETTINGS,
    *_XTTS_SETTINGS,
    *_QWEN_SETTINGS,
    *_WYOMING_SETTINGS,
    *_WHISPER_SETTINGS,
    *_GROK_SETTINGS,
)
