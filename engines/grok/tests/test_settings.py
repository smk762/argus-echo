"""Numeric settings read at import: a blank value, or one that is not a finite number, means the default."""

import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")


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
    assert out.stdout.splitlines()[-1].split() == ["120", "30", str(25 * 1024 * 1024)]
