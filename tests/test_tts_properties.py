"""Property tests (hypothesis) for the tts contract's speaking rate (smk762/argus-echo#172): whatever ``speed`` a
request carries, the rate an engine applies is inside the contract's range. The engines' own copies of this function
are held to the same property in ``engines/xtts/tests/test_copied_helper_properties.py``."""

from __future__ import annotations

import math

from hypothesis import example, given
from hypothesis import strategies as st

from argus_echo.contract.tts import SPEED_MAX, SPEED_MIN, effective_speed

SPEEDS = st.one_of(
    st.none(),
    st.floats(),
    st.floats(0.5, 2.0),
    st.integers(-3, 3),
    st.sampled_from([0.0, -0.0, 0.7, 1.5, float("nan"), float("inf"), float("-inf"), 5e-324, 1.7976931348623157e308]),
)


@given(speed=SPEEDS)
@example(speed=None)
@example(speed=float("nan"))
@example(speed=float("inf"))
@example(speed=float("-inf"))
@example(speed=0.0)
@example(speed=-1.0)
def test_effective_speed_is_within_the_range_and_one_for_no_usable_speed(speed: float | None) -> None:
    rate = effective_speed(speed)
    assert SPEED_MIN <= rate <= SPEED_MAX
    if speed is None or not math.isfinite(speed) or speed <= 0:
        assert rate == 1.0
    else:
        assert rate == (SPEED_MIN if speed < SPEED_MIN else SPEED_MAX if speed > SPEED_MAX else speed)


@given(slower=st.floats(0, 10, exclude_min=True), faster=st.floats(0, 10, exclude_min=True))
def test_a_faster_request_is_never_spoken_slower(slower: float, faster: float) -> None:
    slower, faster = sorted((slower, faster))
    assert effective_speed(slower) <= effective_speed(faster)
