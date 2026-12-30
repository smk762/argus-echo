"""The settings read at import: each under its new and old name, from the environment or the suite file."""

import json
import os
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import declared  # noqa: E402

NEW, OLD = "ARGUS_ECHO_MISO_", "MISO_"
# One value per setting that differs from its default, and what the server makes of it.
CHANGED = {
    "MODEL": ("m/x", "m/x"),
    "DEVICE": ("cpu", "cpu"),
    "PRELOAD": ("1", True),
    "KEEP_ALIVE_GPU": ("-1", -1),
    "KEEP_ALIVE_CPU": ("7", 7),
    "OOM_RETRY_AFTER_S": ("9", 9),
    "STORAGE_BACKEND": ("S3", "s3"),
    "STT_URL": ("http://stt.example/", "http://stt.example"),
    "STT_TIMEOUT_S": ("8", 8),
    "TEMPERATURE": ("0.5", 0.5),
    "TOPK": ("40", 40),
    "DEFAULT_SPEAKER": ("1", 1),
    "NUM_SPEAKERS": ("3", 3),
    "MAX_AUDIO_MS": ("9000", 9000),
    "MIN_WORDS_PER_S": ("2", 2),
    "LENGTH_PAD_S": ("1", 1),
    "FADE_IN_MS": ("6", 6),
    "FADE_OUT_MS": ("20", 20),
    "STREAM_FIRST_FRAMES": ("4", 4),
    "STREAM_DECODE_FRAMES": ("8", 8),
    "CONTEXT_MAX_SEGMENTS": ("1", 1),
    "CONTEXT_MAX_SECONDS": ("10", 10),
    "REF_MAX_SECONDS": ("15", 15),
    "PREPROCESS": ("0", False),
    "ANALYZE_THRESHOLD": ("50", 50),
    "MAX_CLIP_MB": ("2", 2097152),
    "MAX_ARCHIVE_MB": ("3", 3145728),
    "MAX_CLIPS": ("4", 4),
    "GEN_TIMEOUT_PAD_S": ("11", 11),
    "GEN_TIMEOUT_FACTOR": ("5", 5),
    "LOCK_WAIT_S": ("12", 12),
    "STREAM_STALL_S": ("13", 13),
    "STREAM_CHUNK_TIMEOUT_S": ("14", 14),
    "STUCK_AFTER_S": ("99", 99),
    "STUCK_EXIT": ("0", False),
}
ACCESS = {"API_TOKEN", "CLONE_TOKENS", "CLONE_INSECURE", "REQUIRE_CONSENT"}
# Read per request, or when a URL is worked out: test_the_settings_read_later_work_under_both_names.
LATER = {"STT_TOKEN", "PUBLIC_URL", "PUBLIC_HOST"}
# Where the server's name for it differs.
THERE = {
    "MODEL": "MODEL_SOURCE",
    "ANALYZE_THRESHOLD": "ANALYZE_SCORE_THRESHOLD",
    "PREPROCESS": "REF_PREPROCESS",
    "MAX_CLIP_MB": "MAX_CLIP_BYTES",
    "MAX_ARCHIVE_MB": "MAX_ARCHIVE_BYTES",
}


def _read(env, *names):
    code = (
        "import json, sys, miso_server as s; there = json.loads(sys.argv[1]); "
        "print(json.dumps({n: getattr(s, there.get(n, n)) for n in sys.argv[2:]}))"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith((OLD, "ARGUS_"))}
    # The s3 backend refuses to start without credentials; it connects to nothing until it stores something.
    storage = {"S3_ACCESS_KEY_ID": "test", "S3_SECRET_ACCESS_KEY": "test"}
    with tempfile.TemporaryDirectory() as data:
        out = subprocess.run(
            [sys.executable, "-c", code, json.dumps(THERE), *(names or CHANGED)],
            cwd=HERE,
            env=clean | {"ARGUS_ENV_FILE": "off", "MISO_DATA_DIR": data} | storage | env,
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
    assert {NEW + n for n in CHANGED.keys() | LATER} == {s.name for s in declared.SETTINGS} - {
        f"ARGUS_ECHO_{n}" for n in ACCESS
    }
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
        "MAX_CLIPS": 10,
        "KEEP_ALIVE_GPU": 300,
    }


def test_a_blank_switch_keeps_its_default():
    names = ("PREPROCESS", "STUCK_EXIT")
    assert _read({OLD + n: "" for n in names}, *names) == dict.fromkeys(names, True)


@pytest.mark.parametrize("prefix", [NEW, OLD])
def test_the_settings_read_later_work_under_both_names(monkeypatch, prefix):
    import miso_server

    for name in LATER:
        for before in (NEW, OLD):
            monkeypatch.delenv(before + name, raising=False)
    monkeypatch.setenv(prefix + "PUBLIC_HOST", "miso.example")
    assert miso_server._default_public_url() == f"http://miso.example:{miso_server.PORT}"
    monkeypatch.setenv(prefix + "PUBLIC_URL", "https://front.example/")
    assert miso_server._default_public_url() == "https://front.example"
    monkeypatch.setattr(miso_server, "STT_URL", "https://stt.example")
    monkeypatch.setenv("ARGUS_ECHO_API_TOKEN", "caller")
    assert miso_server._stt_auth_headers() == {"Authorization": "Bearer caller"}
    monkeypatch.setenv(prefix + "STT_TOKEN", "its-own")
    assert miso_server._stt_auth_headers() == {"Authorization": "Bearer its-own"}
