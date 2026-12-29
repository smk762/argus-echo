"""Numeric settings read at import: a blank value, or one that is not a finite number, means the default."""

import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(__file__), "..")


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
    assert out.stdout.splitlines()[-1].split() == ["300", "30", str(50 * 1024 * 1024)]
