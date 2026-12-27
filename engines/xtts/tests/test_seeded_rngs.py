"""``_seed_rngs`` seeds python's, numpy's and torch's RNGs from one value, whatever ``int`` it is handed.

``np.random.seed`` only accepts ``[0, 2**32-1]`` and raises ``ValueError`` outside it, after ``random.seed`` has
already run: an out-of-range seed (the request model bounds it — see SynthesiseRequest — but a direct caller need
not) used to leave the generators half-seeded, so a generation drew python's stream from the seed and numpy's and
torch's from wherever they were. The seed is normalised into numpy's range before any of the three is seeded.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from pydantic import ValidationError

import xtts_server as xs

# numpy's range is [0, SEED_MAX]; one past SEED_MAX is the first seed it refuses.
OUT_OF_RANGE = [xs.SEED_MAX + 1, 2**32, 2**64 - 1, 2**63, -1, -(xs.SEED_MAX + 1), -(2**63)]
IN_RANGE = [0, 1, 12345, xs.SEED_MAX]


@pytest.mark.parametrize("seed", IN_RANGE + OUT_OF_RANGE)
def test_every_rng_is_seeded_from_the_same_normalised_seed(seed):
    drawn = xs._seed_rngs(seed)
    assert drawn is None
    got = (random.random(), float(np.random.random()), float(torch.rand(1)))

    want = seed % (xs.SEED_MAX + 1)
    random.seed(want)
    np.random.seed(want)
    torch.manual_seed(want)
    assert got == (random.random(), float(np.random.random()), float(torch.rand(1))), seed


def test_the_request_model_will_not_hand_the_seeder_an_out_of_range_seed():
    assert xs.SynthesiseRequest(text="hi", seed=xs.SEED_MAX).seed == xs.SEED_MAX
    for bad in (-1, xs.SEED_MAX + 1):
        with pytest.raises(ValidationError):
            xs.SynthesiseRequest(text="hi", seed=bad)
