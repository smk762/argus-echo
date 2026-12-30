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
def test_a_float_setting_that_is_not_a_finite_number_is_the_default_at_import(raw, tmp_path):
    env = dict(
        os.environ,
        ARGUS_ENV_FILE="off",
        GROK_DATA_DIR=str(tmp_path),
        GROK_TIMEOUT_S=raw,
        GROK_QUEUE_TIMEOUT_S=raw,
        GROK_MAX_CLIP_MB=raw,
    )
    out = subprocess.run(
        [sys.executable, "-c", "import grok_server as g; print(g.TIMEOUT_S, g.QUEUE_TIMEOUT_S, g.MAX_CLIP_BYTES)"],
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert [float(n) for n in out.stdout.splitlines()[-1].split()] == [120, 30, 25 * 1024 * 1024]


# One value per setting that differs from its default, and what the server makes of it.
CHANGED = {
    "API_BASE": ("https://proxy.example/v1/", "https://proxy.example/v1"),
    "DEFAULT_VOICE": ("rex", "rex"),
    "MAX_CHARS": ("70", 70),
    "DAILY_CHARS": ("5", 5),
    "MAX_AUDIO_S": ("2", 2 * 24000 * 2),
    "TIMEOUT_S": ("7", 7),
    "KEEPALIVE_S": ("8", 8),
    "CONCURRENCY": ("3", 3),
    "QUEUE_TIMEOUT_S": ("4", 4),
    "TEXT_NORMALIZATION": ("1", True),
    "STREAM_LATENCY": ("2", 2),
    "VOICES_TTL_S": ("9", 9),
    "MAX_CLIP_MB": ("6", 6 * 1024 * 1024),
    "PUBLIC_URL": ("https://grok.example/", "https://grok.example"),
    "MEDIA_TTL_S": ("11", 11),
    "MEDIA_MAX_FILES": ("12", 12),
}
NOT_TUNING = {"API_TOKEN", "CLONE_TOKENS", "CLONE_INSECURE", "REQUIRE_CONSENT", "GROK_SYNTHESIS_INSECURE"}


def _read(env, tmp_path):
    code = (
        "import json, sys, grok_server as g; there = {'MAX_CLIP_MB': 'MAX_CLIP_BYTES', 'MAX_AUDIO_S': 'MAX_PCM_BYTES'}; "
        "print(json.dumps({n: getattr(g, there.get(n, n)) for n in sys.argv[1:]}))"
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("GROK_", "ARGUS_"))}
    out = subprocess.run(
        [sys.executable, "-c", code, *CHANGED],
        cwd=HERE,
        env=clean | {"GROK_DATA_DIR": str(tmp_path / "data")} | env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.splitlines()[-1])


def _suite_file(tmp_path, values):
    path = tmp_path / "suite.env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    path.chmod(0o600)
    return {"ARGUS_ENV_FILE": str(path)}


@pytest.mark.parametrize("prefix", ["ARGUS_ECHO_GROK_", "GROK_"])
@pytest.mark.parametrize("where", ["environment", "suite file"])
def test_every_setting_works_under_both_names(tmp_path, prefix, where):
    assert {f"ARGUS_ECHO_GROK_{n}" for n in CHANGED} == {s.name for s in declared.SETTINGS} - {
        f"ARGUS_ECHO_{n}" for n in NOT_TUNING
    }
    values = {prefix + name: raw for name, (raw, _) in CHANGED.items()}
    env = values | {"ARGUS_ENV_FILE": "off"} if where == "environment" else _suite_file(tmp_path, values)
    assert _read(env, tmp_path) == {name: want for name, (_, want) in CHANGED.items()}


def test_the_new_name_wins(tmp_path):
    env = {"ARGUS_ENV_FILE": "off", "ARGUS_ECHO_GROK_DAILY_CHARS": "5", "GROK_DAILY_CHARS": "9"}
    assert _read(env, tmp_path)["DAILY_CHARS"] == 5


def test_a_cap_in_the_environment_beats_the_suite_file_whichever_name_it_has(tmp_path):
    # The file's new name must not lift a spending cap an older deployment still sets under the old one.
    env = _suite_file(tmp_path, {"ARGUS_ECHO_GROK_DAILY_CHARS": "900000"}) | {"GROK_DAILY_CHARS": "5"}
    assert _read(env, tmp_path)["DAILY_CHARS"] == 5


def test_a_blank_url_is_the_default(tmp_path):
    got = _read({"ARGUS_ENV_FILE": "off", "GROK_API_BASE": "", "GROK_PUBLIC_URL": ""}, tmp_path)
    assert (got["API_BASE"], got["PUBLIC_URL"]) == ("https://api.x.ai/v1", "http://localhost:8145")
