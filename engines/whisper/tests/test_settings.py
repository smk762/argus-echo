"""The settings read at import: each under its new and old name, and a number that isn't one means the default."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)

import declared  # noqa: E402


@pytest.mark.parametrize("raw", ["", "abc", "nan"])
def test_a_float_setting_that_is_not_a_finite_number_is_the_default_at_import(raw):
    env = dict(os.environ, ARGUS_ENV_FILE="off", STT_KEEP_ALIVE_GPU=raw, STT_QUEUE_TIMEOUT_S=raw, STT_MAX_UPLOAD_MB=raw)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import stt_server as s; print(s.KEEP_ALIVE_GPU, s.QUEUE_TIMEOUT_S, s.MAX_UPLOAD_BYTES)",
        ],
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert [float(n) for n in out.stdout.splitlines()[-1].split()] == [300, 30, 50 * 1024 * 1024]


# One value per setting that differs from its default, and what the server makes of it.
CHANGED = {
    "DEVICE": ("cpu", "cpu"),
    "COMPUTE_TYPE": ("int8_float16", "int8_float16"),
    "PRELOAD": ("1", True),
    "KEEP_ALIVE_GPU": ("7", 7),
    "KEEP_ALIVE_CPU": ("8", 8),
    "BEAM_SIZE": ("2", 2),
    "MAX_UPLOAD_MB": ("3", 3 * 1024 * 1024),
    "MAX_SECONDS": ("9", 9),
    "QUEUE_TIMEOUT_S": ("4", 4),
    "STREAM_MAX_SESSIONS": ("6", 6),
    "VAD_FILTER": ("0", False),
    "AUDIO_URL_ALLOWED_HOSTS": ("MinIO:9000, b", ["minio:9000", "b"]),
    "AUDIO_URL_MAX_REDIRECTS": ("1", 1),
    "DOWNLOAD_TIMEOUT": ("11", 11),
    "INPUT_FORMATS": ("none", ""),
    "DECODE_TIMEOUT": ("12", 12),
    "CONCURRENCY": ("3", 3),
    "MAX_DECODES": ("5", 5),
    "STREAM_MIN_SILENCE_MS": ("700", 700),
    "STREAM_MAX_UTTERANCE_S": ("20", 20),
    "STREAM_PARTIAL_S": ("0.5", 0.5),
    "VAD_THRESHOLD": ("0.4", 0.4),
}


def _read(env):
    code = (
        "import json, sys, stt_server as s; "
        "print(json.dumps({n: getattr(s, 'MAX_UPLOAD_BYTES' if n == 'MAX_UPLOAD_MB' else n) for n in sys.argv[1:]}))"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("STT_", "ARGUS_"))}
    out = subprocess.run(
        [sys.executable, "-c", code, *CHANGED], cwd=HERE, env=clean | env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("prefix", ["ARGUS_ECHO_WHISPER_", "STT_"])
@pytest.mark.parametrize("where", ["environment", "suite file"])
def test_every_setting_works_under_both_names(tmp_path, prefix, where):
    assert {f"ARGUS_ECHO_WHISPER_{n}" for n in CHANGED} == {s.name for s in declared.SETTINGS} - {
        "ARGUS_ECHO_API_TOKEN"
    }
    values = {prefix + name: raw for name, (raw, _) in CHANGED.items()}
    if where == "environment":
        env = values | {"ARGUS_ENV_FILE": "off"}
    else:
        path = tmp_path / "suite.env"
        path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        path.chmod(0o600)
        env = {"ARGUS_ENV_FILE": str(path)}
    assert _read(env) == {name: want for name, (_, want) in CHANGED.items()}


def test_the_new_name_wins():
    env = {"ARGUS_ENV_FILE": "off", "ARGUS_ECHO_WHISPER_BEAM_SIZE": "2", "STT_BEAM_SIZE": "9"}
    assert _read(env)["BEAM_SIZE"] == 2
