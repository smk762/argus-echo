"""The settings read at import: each under its new and old name, from the environment or the suite file."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)

import declared  # noqa: E402

NEW, OLD = "ARGUS_ECHO_XTTS_", "XTTS_"
# One value per setting that differs from its default, and what the server makes of it.
CHANGED = {
    "DEVICE": ("cpu", "cpu"),
    "PRELOAD": ("1", True),
    "USE_DEEPSPEED": ("1", True),
    "KEEP_ALIVE_GPU": ("-1", -1),
    "KEEP_ALIVE_CPU": ("7", 7),
    "TEMPERATURE": ("0.5", 0.5),
    "STREAM_CHUNK_SIZE": ("40", 40),
    "CPU_FALLBACK": ("off", False),
    "OOM_RETRY_AFTER_S": ("9", 9),
    "RNG_WAIT_S": ("0", 0),
    "GENERATION_THREADS": ("3", 3),
    "PREPROCESS": ("0", False),
    "PREPROCESS_VAD": ("0", False),
    "PREPROCESS_SR": ("22050", 22050),
    "PREPROCESS_LUFS": ("-20", -20),
    "PREPROCESS_HIGHPASS_HZ": ("90", 90),
    "PREPROCESS_HIGHPASS_ORDER": ("2", 2),
    "PREPROCESS_MAX_SECONDS": ("12", 12),
    "PREPROCESS_VAD_PAD": ("0.2", 0.2),
    "PREPROCESS_DENOISE": ("0", False),
    "PREPROCESS_DENOISE_PROP": ("0.5", 0.5),
    "PREPROCESS_DENOISE_SNR_DB": ("25", 25),
    "GPT_COND_LEN": ("12", 12),
    "GPT_COND_CHUNK_LEN": ("6", 6),
    "MAX_REF_LEN": ("10", 10),
    "ANALYZE_THRESHOLD": ("50", 50),
    "MAX_CLIPS": ("4", 4),
    "CLIP_MAX_BYTES": ("1024", 1024),
}
ACCESS = {"API_TOKEN", "CLONE_TOKENS", "CLONE_INSECURE", "REQUIRE_CONSENT"}
# Where the server's name for it differs.
THERE = {"PREPROCESS_LUFS": "PREPROCESS_TARGET_LUFS", "ANALYZE_THRESHOLD": "ANALYZE_SCORE_THRESHOLD"}


def _read(env, *names):
    code = (
        "import json, sys, xtts_server as s; there = json.loads(sys.argv[1]); "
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


def test_a_blank_switch_keeps_its_default():
    names = ("PREPROCESS", "PREPROCESS_VAD", "PREPROCESS_DENOISE", "CPU_FALLBACK")
    assert _read({OLD + n: "" for n in names}, *names) == dict.fromkeys(names, True)
