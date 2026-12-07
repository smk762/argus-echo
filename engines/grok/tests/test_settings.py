"""Numeric settings read at import: a blank value means the default, as argus_cortex.settings.get_int reads ints."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as gs  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.parametrize("raw", ["", "   "])
def test_a_blank_float_setting_is_the_default(monkeypatch, raw):
    monkeypatch.setenv("GROK_TEST_FLOAT", raw)
    assert gs._env_float("GROK_TEST_FLOAT", 120.0) == 120.0


@pytest.mark.parametrize("raw", ["abc", "nan", "inf", "-inf"])
def test_a_float_setting_that_is_not_a_finite_number_is_the_default(monkeypatch, raw):
    monkeypatch.setenv("GROK_TEST_FLOAT", raw)
    assert gs._env_float("GROK_TEST_FLOAT", 30.0) == 30.0


def test_a_float_setting_is_read(monkeypatch):
    monkeypatch.setenv("GROK_TEST_FLOAT", " 2.5 ")
    assert gs._env_float("GROK_TEST_FLOAT", 30.0) == 2.5


def test_the_server_imports_with_its_float_settings_blank(tmp_path):
    env = dict(
        os.environ,
        ARGUS_ENV_FILE="off",
        GROK_DATA_DIR=str(tmp_path),
        GROK_TIMEOUT_S="",
        GROK_QUEUE_TIMEOUT_S="",
        GROK_MAX_CLIP_MB="",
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
    assert out.stdout.splitlines()[-1].split() == ["120", "30", str(25 * 1024 * 1024)]
