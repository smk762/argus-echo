"""The bridges' settings, read at import: each under its new and old name, and which old names the suite file may hold."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)

import declared  # noqa: E402

NEW = "ARGUS_ECHO_WYOMING_"
# One value per setting that differs from its default: the bridge's name for it, the value, what the bridge makes of it.
TTS = {
    "TTS_URL": ("XTTS_URL", "http://tts.example/", "http://tts.example"),
    "TTS_TOKEN": ("TTS_TOKEN", "its-own", "its-own"),
    "TTS_DEFAULT_SPEAKER": ("DEFAULT_SPEAKER", "ryan", "ryan"),
    "TTS_DEFAULT_VOICE": ("DEFAULT_VOICE", "clone:a", "clone:a"),
    "TTS_LANGUAGE": ("DEFAULT_LANGUAGE", "fr", "fr"),
    "TTS_LANGUAGES": ("SUPPORTED_LANGS", "fr, de", ["fr", "de"]),
    "TTS_LIST_SPEAKERS": ("LIST_SPEAKERS", "yes", True),
    "TTS_TIMEOUT": ("REQUEST_TIMEOUT", "7", 7),
    "TTS_PROGRAM_NAME": ("PROGRAM_NAME", "p", "p"),
    "TTS_PROGRAM_DESC": ("PROGRAM_DESC", "d", "d"),
    "TTS_ATTRIBUTION_NAME": ("ATTRIBUTION_NAME", "n", "n"),
    "TTS_ATTRIBUTION_URL": ("ATTRIBUTION_URL", "u", "u"),
}
ASR = {
    "ASR_URL": ("STT_URL", "http://stt.example/", "http://stt.example"),
    "ASR_TOKEN": ("STT_TOKEN", "its-own", "its-own"),
    "ASR_LANGUAGE": ("DEFAULT_LANGUAGE", "fr", "fr"),
    "ASR_TIMEOUT": ("REQUEST_TIMEOUT", "7", 7),
    "ASR_CONNECT_TIMEOUT": ("CONNECT_TIMEOUT", "2", 2),
    "ASR_MAX_SECONDS": ("MAX_SECONDS", "9", 9),
    "ASR_PROGRAM_NAME": ("PROGRAM_NAME", "p", "p"),
    "ASR_PROGRAM_DESC": ("PROGRAM_DESC", "d", "d"),
    "ASR_MODEL_NAME": ("MODEL_NAME", "m", "m"),
    "ASR_ATTRIBUTION_NAME": ("ATTRIBUTION_NAME", "n", "n"),
    "ASR_ATTRIBUTION_URL": ("ATTRIBUTION_URL", "u", "u"),
}
BRIDGES = [("tts_bridge", TTS), ("asr_bridge", ASR)]
OLD = {s.name.removeprefix(NEW): s.aliases for s in declared.SETTINGS if s.name.startswith(NEW)}
# Old names that don't say they are a bridge's.
GENERIC = {name for name, old in OLD.items() if not old[0].startswith("WYOMING_")}


def _read(module, settings, env):
    names = [attribute for attribute, _, _ in settings.values()]
    code = f"import json, sys, {module} as m; print(json.dumps([getattr(m, n) for n in sys.argv[1:]]))"
    ours = {name for s in declared.SETTINGS for name in (s.name, *s.aliases)}
    clean = {k: v for k, v in os.environ.items() if k not in ours}
    out = subprocess.run(
        [sys.executable, "-c", code, *names],
        cwd=HERE,
        env=clean | {"ARGUS_ENV_FILE": "off"} | env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return dict(zip(settings, json.loads(out.stdout.splitlines()[-1]), strict=True))


def _suite_file(tmp_path, values):
    path = tmp_path / "suite.env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    path.chmod(0o600)
    return {"ARGUS_ENV_FILE": str(path)}


def test_every_setting_is_covered():
    assert {*TTS, *ASR, "URI"} == set(OLD)
    assert {"TTS_URL", "TTS_TOKEN", "TTS_DEFAULT_SPEAKER", "ASR_URL", "ASR_TOKEN"} == GENERIC


@pytest.mark.parametrize(("module", "settings"), BRIDGES)
def test_every_setting_works_under_both_names(tmp_path, module, settings):
    want = {name: value for name, (_, _, value) in settings.items()}
    new = {NEW + name: raw for name, (_, raw, _) in settings.items()}
    old = {OLD[name][0]: raw for name, (_, raw, _) in settings.items()}
    assert _read(module, settings, new) == want
    assert _read(module, settings, old) == want
    assert _read(module, settings, _suite_file(tmp_path, new)) == want


@pytest.mark.parametrize(("module", "settings"), BRIDGES)
def test_a_generic_old_name_in_the_suite_file_is_not_a_bridges(tmp_path, module, settings):
    # The bridges never read these there: another program's TTS_URL or STT_TOKEN must not redirect one, or hand it a token.
    default = _read(module, settings, {})
    old = {alias: settings[name][1] for name in settings for alias in OLD[name]}
    got = _read(module, settings, _suite_file(tmp_path, old))
    assert got == {name: default[name] if name in GENERIC else settings[name][2] for name in settings}


def test_the_legacy_xtts_url_is_still_read():
    pick = {"TTS_URL": TTS["TTS_URL"]}
    assert _read("tts_bridge", pick, {"XTTS_URL": "http://a"}) == {"TTS_URL": "http://a"}
    assert _read("tts_bridge", pick, {"XTTS_URL": "http://a", "TTS_URL": "http://b"}) == {"TTS_URL": "http://b"}


@pytest.mark.parametrize(("module", "name", "old"), [("tts_bridge", "TTS", "TTS"), ("asr_bridge", "ASR", "STT")])
def test_the_new_name_wins_and_a_bad_number_or_a_blank_is_the_default(module, name, old):
    settings = {"tts_bridge": TTS, "asr_bridge": ASR}[module]
    env = {f"{NEW}{name}_URL": "http://new", f"{old}_URL": "http://old", f"WYOMING_{name}_TIMEOUT": "soon"}
    got = _read(module, settings, env | {f"WYOMING_{name}_PROGRAM_DESC": ""})
    default = _read(module, settings, {})
    assert got == default | {f"{name}_URL": "http://new"}
