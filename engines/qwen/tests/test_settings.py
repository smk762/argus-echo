"""The settings read at import: each under its new and old name, from the environment or the suite file."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)

import declared  # noqa: E402

NEW, OLD = "ARGUS_ECHO_QWEN_", "TTS_"
# One value per setting that differs from its default, and what the server makes of it.
CHANGED = {
    "DEVICE": ("cpu", "cpu"),
    "LOAD_MODELS": ("base", "base"),
    "DEFAULT_SPEAKER": ("ryan", "ryan"),
    "PRELOAD": ("1", True),
    "KEEP_ALIVE_GPU": ("-1", -1),
    "KEEP_ALIVE_CPU": ("7", 7),
    "RNG_WAIT_S": ("0", 0),
    "GENERATION_THREADS": ("3", 3),
    "MAX_NEW_TOKENS": ("99", 99),
    "MAX_NEW_TOKENS_CEILING": ("500", 500),
    "MAX_CLIPS": ("4", 4),
    "CLIP_MAX_BYTES": ("1024", 1024),
    "CLIP_MAX_SECONDS": ("20", 20),
    "ANALYZE_THRESHOLD": ("50", 50),
}
ACCESS = {"API_TOKEN", "CLONE_TOKENS", "CLONE_INSECURE", "REQUIRE_CONSENT"}
# Where the server's name for it differs.
THERE = {
    "MAX_NEW_TOKENS": "TTS_MAX_NEW_TOKENS",
    "MAX_NEW_TOKENS_CEILING": "TTS_MAX_NEW_TOKENS_CEILING",
    "ANALYZE_THRESHOLD": "ANALYZE_SCORE_THRESHOLD",
}


def _read(env, *names):
    code = (
        "import json, sys, tts_server as s; there = json.loads(sys.argv[1]); "
        "print(json.dumps({n: getattr(s, there.get(n, n)) for n in sys.argv[2:]}))"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith((OLD, "ARGUS_"))}
    out = subprocess.run(
        [sys.executable, "-c", code, json.dumps(THERE), *(names or CHANGED)],
        cwd=HERE,
        env=clean | {"ARGUS_ENV_FILE": "off"} | env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.splitlines()[-1])


def _suite_file(tmp_path, values):
    path = tmp_path / "suite.env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    path.chmod(0o600)
    return {"ARGUS_ENV_FILE": str(path)}


@pytest.mark.parametrize("prefix", [NEW, OLD])
@pytest.mark.parametrize("where", ["environment", "suite file"])
def test_every_setting_works_under_both_names(tmp_path, prefix, where):
    assert {NEW + n for n in CHANGED} == {s.name for s in declared.SETTINGS} - {f"ARGUS_ECHO_{n}" for n in ACCESS}
    values = {prefix + name: raw for name, (raw, _) in CHANGED.items()}
    env = values if where == "environment" else _suite_file(tmp_path, values)
    assert _read(env) == {name: want for name, (_, want) in CHANGED.items()}


def test_the_new_name_wins():
    assert _read({NEW + "MAX_CLIPS": "5", OLD + "MAX_CLIPS": "9"}, "MAX_CLIPS") == {"MAX_CLIPS": 5}


def test_a_cap_in_the_environment_beats_the_suite_file_whichever_name_it_has(tmp_path):
    env = _suite_file(tmp_path, {NEW + "MAX_CLIPS": "900"}) | {OLD + "MAX_CLIPS": "5"}
    assert _read(env, "MAX_CLIPS") == {"MAX_CLIPS": 5}


@pytest.mark.parametrize("raw", ["", "abc"])
def test_a_setting_that_is_blank_or_not_a_number_is_the_default(raw):
    assert _read({OLD + "MAX_CLIPS": raw, OLD + "KEEP_ALIVE_GPU": raw}, "MAX_CLIPS", "KEEP_ALIVE_GPU") == {
        "MAX_CLIPS": 16,
        "KEEP_ALIVE_GPU": 120,
    }
