"""MISO_NUM_SPEAKERS is read once at startup: a value that is not a non-negative integer stops the server from
importing, instead of making GET /speakers answer 500 on every call."""

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class NumSpeakersStartupTest(unittest.TestCase):
    def _import_with(self, value: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, MISO_NUM_SPEAKERS=value, ARGUS_ENV_FILE="off", PYTHONPATH=HERE)
        with tempfile.TemporaryDirectory() as cwd:
            return subprocess.run(
                [sys.executable, "-c", "import miso_server"],
                env=env,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=120,
            )

    def test_non_integer_fails_at_startup_not_per_request(self):
        r = self._import_with("two")
        self.assertNotEqual(r.returncode, 0, "a non-integer MISO_NUM_SPEAKERS must stop startup")
        self.assertIn("MISO_NUM_SPEAKERS", r.stderr)

    def test_negative_fails_at_startup(self):
        r = self._import_with("-1")
        self.assertNotEqual(r.returncode, 0, "a negative MISO_NUM_SPEAKERS must stop startup")
        self.assertIn("MISO_NUM_SPEAKERS", r.stderr)


if __name__ == "__main__":
    unittest.main()
