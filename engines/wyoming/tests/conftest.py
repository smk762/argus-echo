"""Keep a developer's suite file out of the tests: the bridges read the caller token through argus_cortex.settings."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"
