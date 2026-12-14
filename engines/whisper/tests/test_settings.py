"""Numeric settings read at import: a blank value means the default, as argus_cortex.settings.get_int reads ints."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import stt_server  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.parametrize("raw", ["", "   "])
def test_a_blank_float_setting_is_the_default(monkeypatch, raw):
    monkeypatch.setenv("STT_TEST_FLOAT", raw)
    assert stt_server._env_float("STT_TEST_FLOAT", 300.0) == 300.0


@pytest.mark.parametrize("raw", ["abc", "nan", "inf", "-inf"])
def test_a_float_setting_that_is_not_a_finite_number_is_the_default(monkeypatch, raw):
    monkeypatch.setenv("STT_TEST_FLOAT", raw)
    assert stt_server._env_float("STT_TEST_FLOAT", 30.0) == 30.0


def test_a_float_setting_is_read(monkeypatch):
    monkeypatch.setenv("STT_TEST_FLOAT", " -1.5 ")
    assert stt_server._env_float("STT_TEST_FLOAT", 30.0) == -1.5


def test_the_server_imports_with_its_float_settings_blank():
    env = dict(os.environ, ARGUS_ENV_FILE="off", STT_KEEP_ALIVE_GPU="", STT_QUEUE_TIMEOUT_S="", STT_MAX_UPLOAD_MB="")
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
    assert out.stdout.splitlines()[-1].split() == ["300", "30", str(50 * 1024 * 1024)]
