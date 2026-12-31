"""``argus_echo.settings`` against what it describes: ``.env.example``, compose.yaml and each engine's own list."""

from __future__ import annotations

import importlib.util
import re
import shlex
from pathlib import Path

import pytest
from argus_cortex.settings import Setting, render_env_example

from argus_echo.settings import SETTINGS

ROOT = Path(__file__).resolve().parents[1]
DECLARED = sorted((ROOT / "engines").glob("*/declared.py"))
BY_NAME = {setting.name: setting for setting in SETTINGS}
RENAMED = {
    "ARGUS_ECHO_API_TOKEN": "ECHO_API_TOKEN",
    "ARGUS_ECHO_CLONE_TOKENS": "ECHO_CLONE_TOKENS",
    "ARGUS_ECHO_CLONE_INSECURE": "ECHO_CLONE_INSECURE",
    "ARGUS_ECHO_REQUIRE_CONSENT": "ECHO_REQUIRE_CONSENT",
    "ARGUS_ECHO_GROK_SYNTHESIS_INSECURE": "GROK_SYNTHESIS_INSECURE",
}
# Whisper's settings had two old names: WHISPER_* in .env, and STT_* in the container, where compose put them.
WHISPER = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_WHISPER_")}
# Grok's had one: GROK_* in both.
GROK = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_GROK_") and s.name not in RENAMED}
# Miso's had one, MISO_*, and Miso reads one older name for its STT URL by itself (stt_opt_in.py).
MISO = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_MISO_")}
# XTTS's had one, XTTS_*; Qwen's had two, as Whisper's did: QWEN_* in .env and TTS_* in the container.
XTTS = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_XTTS_")}
QWEN = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_QWEN_")}
# The Wyoming bridges' had one per bridge, WYOMING_*. Compose hands them over under the container's own names.
WYOMING = {s.name: s.aliases[0] for s in SETTINGS if s.name.startswith("ARGUS_ECHO_WYOMING_")}
# What compose calls a setting in the container, where that isn't its old name in .env.
IN_CONTAINER = {"WHISPER_": "STT_", "QWEN_": "TTS_"}
# Read by whisper's server only: compose has never passed them, so .env.example doesn't list them.
WHISPER_ENGINE_ONLY = {
    f"ARGUS_ECHO_WHISPER_{name}"
    for name in (
        "COMPUTE_TYPE",
        "CONCURRENCY",
        "MAX_DECODES",
        "STREAM_MIN_SILENCE_MS",
        "STREAM_MAX_UTTERANCE_S",
        "STREAM_PARTIAL_S",
        "VAD_THRESHOLD",
    )
}
# The same, for Grok's server.
GROK_ENGINE_ONLY = {
    f"ARGUS_ECHO_GROK_{name}"
    for name in ("MAX_AUDIO_S", "TIMEOUT_S", "KEEPALIVE_S", "QUEUE_TIMEOUT_S", "VOICES_TTL_S", "MAX_CLIP_MB")
}
# The same, for XTTS's and Qwen's servers.
XTTS_ENGINE_ONLY = {
    f"ARGUS_ECHO_XTTS_{name}"
    for name in (
        "USE_DEEPSPEED",
        "TEMPERATURE",
        "STREAM_CHUNK_SIZE",
        "RNG_WAIT_S",
        "GENERATION_THREADS",
        "PREPROCESS",
        "PREPROCESS_VAD",
        "PREPROCESS_SR",
        "PREPROCESS_LUFS",
        "PREPROCESS_HIGHPASS_HZ",
        "PREPROCESS_HIGHPASS_ORDER",
        "PREPROCESS_MAX_SECONDS",
        "PREPROCESS_VAD_PAD",
        "PREPROCESS_DENOISE",
        "PREPROCESS_DENOISE_PROP",
        "PREPROCESS_DENOISE_SNR_DB",
        "GPT_COND_LEN",
        "GPT_COND_CHUNK_LEN",
        "MAX_REF_LEN",
        "ANALYZE_THRESHOLD",
        "MAX_CLIPS",
        "CLIP_MAX_BYTES",
    )
}
QWEN_ENGINE_ONLY = {
    f"ARGUS_ECHO_QWEN_{name}"
    for name in (
        "RNG_WAIT_S",
        "GENERATION_THREADS",
        "MAX_NEW_TOKENS",
        "MAX_NEW_TOKENS_CEILING",
        "MAX_CLIPS",
        "CLIP_MAX_BYTES",
        "CLIP_MAX_SECONDS",
        "ANALYZE_THRESHOLD",
    )
}
MISO_ENGINE_ONLY = {
    f"ARGUS_ECHO_MISO_{name}"
    for name in (
        "DEVICE",
        "OOM_RETRY_AFTER_S",
        "PUBLIC_HOST",
        "TEMPERATURE",
        "TOPK",
        "DEFAULT_SPEAKER",
        "NUM_SPEAKERS",
        "MAX_AUDIO_MS",
        "MIN_WORDS_PER_S",
        "LENGTH_PAD_S",
        "FADE_IN_MS",
        "FADE_OUT_MS",
        "STREAM_FIRST_FRAMES",
        "STREAM_DECODE_FRAMES",
        "CONTEXT_MAX_SEGMENTS",
        "CONTEXT_MAX_SECONDS",
        "REF_MAX_SECONDS",
        "PREPROCESS",
        "ANALYZE_THRESHOLD",
        "MAX_CLIP_MB",
        "MAX_ARCHIVE_MB",
        "MAX_CLIPS",
        "GEN_TIMEOUT_PAD_S",
        "GEN_TIMEOUT_FACTOR",
        "LOCK_WAIT_S",
        "STREAM_STALL_S",
        "STREAM_CHUNK_TIMEOUT_S",
        "STUCK_AFTER_S",
        "STUCK_EXIT",
    )
}
ENGINE_ONLY = MISO_ENGINE_ONLY | WHISPER_ENGINE_ONLY | GROK_ENGINE_ONLY | XTTS_ENGINE_ONLY | QWEN_ENGINE_ONLY
# Read by the docker compose command or compose.suite.yaml, or only by a server started by hand.
NOT_IN_COMPOSE = {
    "COMPOSE_FILE",
    "COMPOSE_PROFILES",
    "ARGUS_SUITE_DIR",
    "ARGUS_ECHO_CLONE_INSECURE",
    "ARGUS_ECHO_GROK_SYNTHESIS_INSECURE",
}
# Suite-wide peer URLs, documented by the WYOMING_*_ENGINE_URL settings that fall back to them.
PEER_URLS = {"ARGUS_XTTS_URL", "ARGUS_MISO_URL", "ARGUS_TTS_URL", "ARGUS_GROK_URL", "ARGUS_WHISPER_URL"}


def _in_container(old: str) -> str:
    for host, container in IN_CONTAINER.items():
        if old.startswith(host):
            return old.replace(host, container, 1)
    return old


def _load(path: Path) -> tuple[Setting, ...]:
    # By path: every engine calls its list `declared`, and none is on this environment's path.
    spec = importlib.util.spec_from_file_location(f"declared_{path.parent.name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings: tuple[Setting, ...] = module.SETTINGS
    return settings


def _host_variables(compose: str) -> dict[str, set[str | None]]:
    """Every variable compose takes from the host, with the defaults it gives it (None: passed only when set)."""
    code = "\n".join(re.split(r"(?:^|\s)#", line, maxsplit=1)[0] for line in compose.splitlines())
    found: dict[str, set[str | None]] = {}

    braced = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:(:?[-?+])(.*))?$", re.S)

    def scan(text: str) -> None:
        start = 0
        while (at := text.find("${", start)) >= 0:
            depth, end = 1, at + 2
            while depth:
                depth += {"{": 1, "}": -1}.get(text[end], 0)
                end += 1
            body = text[at + 2 : end - 1]
            if match := braced.fullmatch(body):
                name, op, rest = match.group(1), match.group(2), match.group(3) or ""
                found.setdefault(name, set()).add(rest if op in (":-", "-") else None)
                scan(rest)
            else:
                name, sep, default = body.partition(":-")
                found.setdefault(name, set()).add(default if sep else None)
                scan(default)
            start = end

    scan(code)
    for name in re.findall(r"^      ([A-Z][A-Z0-9_]*):\s*$", code, re.M):
        found.setdefault(name, set()).add(None)
    return found


COMPOSE = _host_variables((ROOT / "compose.yaml").read_text())


def test_env_example_is_the_one_the_settings_render() -> None:
    command = "python -m argus_cortex.settings --env-example argus_echo.settings:SETTINGS"
    assert (ROOT / ".env.example").read_text() == render_env_example(SETTINGS, command=command)


def test_every_host_variable_of_compose_is_declared() -> None:
    assert (
        set(COMPOSE) - set(BY_NAME) - set((RENAMED | WHISPER | GROK | XTTS | QWEN | WYOMING | MISO).values())
        == PEER_URLS
    )
    assert set(BY_NAME) - set(COMPOSE) == NOT_IN_COMPOSE


def _mismatched_compose_defaults(
    settings: tuple[Setting, ...],
    compose: dict[str, set[str | None]],
) -> dict[str, tuple[str, set[str | None] | None]]:
    def used(setting: Setting) -> set[str | None] | None:
        # A renamed one falls back to its old name, which carries the default: ${NEW:-${OLD:-default}}.
        for old in setting.aliases:
            if compose.get(setting.name) == {f"${{{old}:-{setting.default}}}"}:
                return compose.get(old)
        return compose.get(setting.name)

    return {
        setting.name: (setting.default, used(setting))
        for setting in settings
        if setting.default is not None and used(setting) != {setting.default}
    }


def test_a_declared_default_is_the_one_compose_uses() -> None:
    assert _mismatched_compose_defaults(SETTINGS, COMPOSE) == {}
    sample = tuple(s for s in SETTINGS if s.default is not None)[:2]
    assert len(sample) == 2
    first, second = sample
    partial_compose: dict[str, set[str | None]] = {second.name: {f"{second.default}-other"}}
    assert _mismatched_compose_defaults(sample, partial_compose) == {
        first.name: (first.default, None),
        second.name: (second.default, {f"{second.default}-other"}),
    }


def test_the_host_variable_scan_reads_nested_and_passed_through_names() -> None:
    compose = (
        "    environment:\n"
        "      A: ${X:-${Y:-1}}  # ${NOT_THIS}\n"
        "      B:  # passed through\n"
        "      C: fixed\n"
        "      D: ${Z-2}\n"
        "      E: ${W?missing} ${V:?empty} ${P:+${Q-3}}\n"
    )
    assert _host_variables(compose) == {
        "X": {"${Y:-1}"},
        "Y": {"1"},
        "B": {None},
        "Z": {"2"},
        "W": {None},
        "V": {None},
        "P": {None},
        "Q": {"3"},
    }


def test_the_renamed_settings_keep_their_old_names() -> None:
    assert {s.name: s.aliases for s in SETTINGS if s.aliases} == {
        new: (old,) for new, old in (RENAMED | WHISPER | GROK | XTTS | QWEN | WYOMING | MISO).items()
    }
    for engine in (WHISPER, GROK, XTTS, QWEN, WYOMING, MISO):
        assert engine and all(new == f"ARGUS_ECHO_{old}" for new, old in engine.items())


@pytest.mark.parametrize("path", DECLARED, ids=lambda path: path.parent.name)
def test_an_engines_own_copy_matches(path: Path) -> None:
    # Engines don't share code, so each declares what it reads: a name, alias or default changed in one must reach all.
    for setting in _load(path):
        if setting.name in ENGINE_ONLY or setting.name.startswith("ARGUS_ECHO_WYOMING_"):
            assert setting.name not in BY_NAME
            continue
        ours = BY_NAME[setting.name]
        if setting.name in WHISPER | QWEN:
            old = _in_container(ours.aliases[0])
            assert (setting.aliases, setting.default, setting.secret) == ((old,), ours.default, ours.secret), setting
            continue
        # Compose works Grok's public URL out from GROK_PORT, so .env.example shows it as an example, not a default.
        default = ours.example if setting.name == "ARGUS_ECHO_GROK_PUBLIC_URL" else ours.default
        assert (setting.aliases, setting.default, setting.secret) == (ours.aliases, default, ours.secret), setting


def test_whisper_and_qwen_copy_check_catches_secret_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "ARGUS_ECHO_WHISPER_FAKE_SECRET"
    ours = Setting(name, "Synthetic secret setting.", aliases=("WHISPER_FAKE_SECRET",), secret=True)
    copy = Setting(name, "Synthetic secret setting.", aliases=("STT_FAKE_SECRET",), secret=False)
    monkeypatch.setitem(BY_NAME, name, ours)
    monkeypatch.setitem(WHISPER, name, "WHISPER_FAKE_SECRET")
    monkeypatch.setattr(__import__(__name__), "_load", lambda _p: (copy,))
    with pytest.raises(AssertionError):
        test_an_engines_own_copy_matches(ROOT / "engines/whisper/declared.py")


def test_every_engine_declares_its_access_settings() -> None:
    clone = {"ARGUS_ECHO_CLONE_TOKENS", "ARGUS_ECHO_CLONE_INSECURE", "ARGUS_ECHO_REQUIRE_CONSENT"}
    caller = {"ARGUS_ECHO_API_TOKEN"}
    bridge = {s.name for s in _load(ROOT / "engines/wyoming/declared.py") if "_WYOMING_" in s.name}
    assert bridge
    assert {path.parent.name: {s.name for s in _load(path)} for path in DECLARED} == {
        "miso": caller | clone | set(MISO) | MISO_ENGINE_ONLY,
        "xtts": caller | clone | set(XTTS) | XTTS_ENGINE_ONLY,
        "qwen": caller | clone | set(QWEN) | QWEN_ENGINE_ONLY,
        "grok": caller | clone | {"ARGUS_ECHO_GROK_SYNTHESIS_INSECURE"} | set(GROK) | GROK_ENGINE_ONLY,
        "whisper": caller | set(WHISPER) | WHISPER_ENGINE_ONLY,
        "wyoming": caller | bridge,
    }


def test_compose_hands_every_engine_an_access_setting_under_both_names() -> None:
    # An image built before the rename ignores the new name, which would switch a check off without a word.
    compose = (ROOT / "compose.yaml").read_text()
    for new, old in RENAMED.items():
        if new in NOT_IN_COMPOSE:
            continue
        passed = len(re.findall(rf"^      {new}:(?:\s+#.*)?$", compose, re.M))
        mirrored = len(re.findall(rf"^      {old}: \$\{{{new}:-\$\{{{old}:-\}}\}}", compose, re.M))
        assert passed == mirrored > 0, new


@pytest.mark.parametrize("engine", [WHISPER, XTTS, QWEN], ids=["whisper", "xtts", "qwen"])
def test_compose_hands_an_engine_each_setting_under_both_names(engine: dict[str, str]) -> None:
    # As above: an older image would drop a tighter cap, redirect limit or keep-alive without a word.
    compose = (ROOT / "compose.yaml").read_text()
    for new, old in engine.items():
        value = re.escape(f"${{{new}:-${{{old}:-{BY_NAME[new].default}}}}}")
        for name in (new, _in_container(old)):
            assert len(re.findall(rf"^      {name}: {value}(?:\s+#.*)?$", compose, re.M)) == 1, name


def test_compose_hands_grok_each_setting_under_both_names() -> None:
    # An older image that missed DAILY_CHARS would spend up to its default, and one that missed API_BASE would send the
    # key to xAI, not to the proxy it was meant for.
    compose = (ROOT / "compose.yaml").read_text()
    for new, old in GROK.items():
        default = BY_NAME[new].default or "http://localhost:${GROK_PORT:-8145}"
        value = re.escape(f"${{{new}:-${{{old}:-{default}}}}}")
        for name in (new, old):
            assert len(re.findall(rf"^      {name}: {value}(?:\s+#.*)?$", compose, re.M)) == 1, name


def test_compose_hands_miso_each_setting_under_both_names() -> None:
    compose = (ROOT / "compose.yaml").read_text()
    for new, old in MISO.items():
        if new in {"ARGUS_ECHO_MISO_STT_URL", "ARGUS_ECHO_MISO_STT_TOKEN"}:
            # Passed only when set. The old name carries `off` to an older image; blank there is unset.
            assert len(re.findall(rf"^      {new}:(?:\s+#.*)?$", compose, re.M)) == 1, new
            value, names = re.escape(f"${{{new}:-${{{old}:-}}}}"), (old,)
        else:
            default = BY_NAME[new].default or "http://localhost:${MISO_PORT:-8140}"
            value, names = re.escape(f"${{{new}:-${{{old}:-{default}}}}}"), (new, old)
        for name in names:
            assert len(re.findall(rf"^      {name}: {value}(?:\s+#.*)?$", compose, re.M)) == 1, name


def test_compose_hands_a_bridge_each_setting_under_both_names() -> None:
    # An older image that missed TTS_URL would send Home Assistant's text, and the bridge's token, to another engine.
    compose = (ROOT / "compose.yaml").read_text()
    aliases = {s.name: s.aliases[0] for s in _load(ROOT / "engines/wyoming/declared.py") if "_WYOMING_" in s.name}
    blocks = re.findall(r"^  (wyoming-[a-z0-9-]+):.*\n((?:(?:    .*)?\n)+)", compose, re.M)
    assert len(blocks) == 5
    for bridge, block in blocks:
        passed = dict(re.findall(r"^      ([A-Z_]+): (.*?)(?:\s+#.*)?$", block, re.M))
        new = {name for name in passed if name in aliases}
        assert {aliases[name]: passed[name] for name in new} == {
            name: value for name, value in passed.items() if name in aliases.values()
        }, bridge
        kind = "ASR" if bridge == "wyoming-whisper" else "TTS"
        assert {f"ARGUS_ECHO_WYOMING_{kind}_URL", f"ARGUS_ECHO_WYOMING_{kind}_TOKEN"} <= new, bridge
        # A bridge listens on loopback by default, which a published port can't reach.
        port = re.search(r'^      - "\$\{WYOMING_BIND:-127\.0\.0\.1\}:.*:(\d+)"$', block, re.M)
        assert port and passed["ARGUS_ECHO_WYOMING_URI"] == f"tcp://0.0.0.0:{port[1]}", bridge
        assert set(passed) == new | {aliases[name] for name in new} | {"ARGUS_PLAIN_HTTP_KEY_HOSTS"}, bridge


def _quoted_setting_names(source: str, names: set[str]) -> set[str]:
    return {name for name in names if re.search(rf"""["']{re.escape(name)}["']""", source)}


def _dockerfile_setting_names(dockerfile: str, names: set[str]) -> set[str]:
    found = set()
    logical = re.sub(r"\\\s*\n", " ", dockerfile)
    for line in logical.splitlines():
        match = re.match(r"\s*(ENV|ARG)\s+(.+)$", line)
        if not match:
            continue
        instruction, tokens = match.groups()
        for token in shlex.split(tokens):
            key = token.split("=", 1)[0]
            if key in names:
                found.add(key)
            if instruction == "ENV" and "=" not in token:
                break
    return found


@pytest.mark.parametrize(
    ("engine", "module"),
    [
        ("whisper", "stt_server.py"),
        ("grok", "grok_server.py"),
        ("xtts", "xtts_server.py"),
        ("qwen", "tts_server.py"),
        ("miso", "miso_server.py"),
        ("miso", "stt_opt_in.py"),
        ("wyoming", "tts_bridge.py"),
        ("wyoming", "asr_bridge.py"),
    ],
)
def test_a_server_reads_no_renamed_setting_by_its_name(engine: str, module: str) -> None:
    server = (ROOT / "engines" / engine / module).read_text()
    names = {n for s in _load(ROOT / "engines" / engine / "declared.py") for n in (s.name, *s.aliases)}
    assert not _quoted_setting_names(server, names)
    dockerfile = (ROOT / "engines" / engine / "Dockerfile").read_text()
    assert not _dockerfile_setting_names(dockerfile, names)


def test_setting_name_scans_catch_single_quotes_and_escape_metacharacters() -> None:
    assert _quoted_setting_names("os.getenv('STT_MODEL')", {"STT_MODEL"}) == {"STT_MODEL"}
    assert _quoted_setting_names('os.getenv("STT_MODEL")', {"STT_MODEL"}) == {"STT_MODEL"}
    assert _quoted_setting_names("os.getenv('STTXMODEL')", {"STT.MODEL"}) == set()
    assert _dockerfile_setting_names("ENV STT.MODEL=1\n", {"STT.MODEL"}) == {"STT.MODEL"}
    assert _dockerfile_setting_names("ENV STT.MODEL 1\n", {"STT.MODEL"}) == {"STT.MODEL"}
    assert _dockerfile_setting_names("ENV A=1 STT.MODEL=2\n", {"STT.MODEL"}) == {"STT.MODEL"}
    assert _dockerfile_setting_names("ARG STT.MODEL\n", {"STT.MODEL"}) == {"STT.MODEL"}
    assert _dockerfile_setting_names("ENV STTXMODEL=1\n", {"STT.MODEL"}) == set()


def test_no_engine_reads_an_access_setting_past_its_declaration() -> None:
    # os.environ.get("ECHO_REQUIRE_CONSENT") would miss the new name, and leave the check off.
    names = "|".join((*RENAMED, *RENAMED.values()))
    read = re.compile(rf"""(?:getenv|environ\.get|environ\[|settings\.get(?:_int)?)\(?\s*["'](?:{names})["']""")
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "engines").glob("*/*.py")
        if not path.name.startswith(("test_", "conftest")) and read.search(path.read_text())
    ]
    assert offenders == []
    assert read.search('os.environ.get("ECHO_REQUIRE_CONSENT", "")') and read.search('getenv("ARGUS_ECHO_API_TOKEN")')
