"""Property tests (hypothesis) for the helpers each TTS engine carries its own copy of (smk762/argus-echo#172): every
property runs against every copy, and the copies must answer alike.

The engines share no code but argus-cortex (ADR-0001), so ``_effective_speed`` is repeated in the servers that stretch
their audio. A copy that drifts is a bug in one engine that
the others' tests can't see, so this file loads the sibling servers by path and compares them. It lives with XTTS
because this engine's test requirements cover what the four servers import; none of them imports torch or a model
until a request needs one.

- ``_effective_speed``: always within the contract's range, and 1.0 for unset, non-positive and non-finite speeds.
"""

import importlib.util
import math
import os
import sys
import tempfile
from pathlib import Path

import pytest
import structlog
import xtts_server
from hypothesis import given
from hypothesis import strategies as st

ENGINES_DIR = Path(__file__).resolve().parents[2]
# Miso makes its local store at import (./miso-data unless told otherwise): keep it out of the checkout.
_miso_data = tempfile.TemporaryDirectory(prefix="miso-data-")
os.environ.setdefault("MISO_DATA_DIR", _miso_data.name)


def _load(engine: str, module: str):
    """A sibling engine's server, imported from its own directory under its own module name."""
    # Miso wraps structlog's get_logger and configure at import. Put them back, so this engine's other tests run
    # with the structlog they run with when this file isn't collected.
    kept = (structlog.get_logger, structlog.stdlib.get_logger, structlog.configure)
    # Servers import modules that sit beside them (miso: stt_opt_in). pytest's cwd is this engine, so that
    # directory has to be on the path for the import, the same as when the server is started from there.
    engine_dir = str(ENGINES_DIR / engine)
    sys.path.insert(0, engine_dir)
    # Every engine has its own `declared` module: import this one's, then put xtts's back.
    declared = sys.modules.pop("declared", None)
    try:
        spec = importlib.util.spec_from_file_location(module, ENGINES_DIR / engine / f"{module}.py")
        server = importlib.util.module_from_spec(spec)
        sys.modules[module] = server
        spec.loader.exec_module(server)
    finally:
        structlog.get_logger, structlog.stdlib.get_logger, structlog.configure = kept
        sys.path.remove(engine_dir)
        sys.modules.pop("declared", None)
        if declared is not None:
            sys.modules["declared"] = declared
    return server


SERVERS = {
    "xtts": xtts_server,
    "qwen": _load("qwen", "tts_server"),
    "miso": _load("miso", "miso_server"),
    "grok": _load("grok", "grok_server"),
}
# Which engines carry which helper. test_every_copy_is_covered fails when a server gains or loses one, so a new copy
# can't go untested and a renamed one can't drop out unnoticed.
COPIES = {
    "_effective_speed": ["miso", "qwen", "xtts"],
}


def _copies(helper: str) -> dict:
    return {engine: getattr(SERVERS[engine], helper) for engine in COPIES[helper]}


def _assert_alike(outcomes: dict) -> None:
    first = next(iter(outcomes.values()))
    assert all(outcome == first for outcome in outcomes.values()), outcomes


@pytest.mark.parametrize("helper", sorted(COPIES))
def test_every_copy_is_covered(helper):
    assert sorted(engine for engine, server in SERVERS.items() if hasattr(server, helper)) == COPIES[helper]


# ── speed ─────────────────────────────────────────────────────────────────────

SPEEDS = st.one_of(
    st.none(),
    st.floats(),
    st.floats(0.5, 2.0),
    st.integers(-3, 3),
    st.sampled_from([0.0, -0.0, 0.7, 1.5, float("nan"), float("inf"), float("-inf"), 5e-324, 1.7976931348623157e308]),
)


@given(speed=SPEEDS)
def test_effective_speed_is_within_the_range_and_one_for_no_usable_speed_in_every_engine(speed):
    for engine, effective_speed in _copies("_effective_speed").items():
        low, high = SERVERS[engine].SPEED_MIN, SERVERS[engine].SPEED_MAX
        assert (low, high) == (0.7, 1.5), engine  # the tts contract's range (argus_echo.contract.tts)
        rate = effective_speed(speed)
        assert low <= rate <= high, (engine, rate)
        if speed is None or not math.isfinite(speed) or speed <= 0:
            assert rate == 1.0, (engine, rate)
        else:
            assert rate == (low if speed < low else high if speed > high else speed), (engine, rate)
