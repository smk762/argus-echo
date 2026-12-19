"""The tensors strategy fills int16 and bool arrays too, not only floats.

Property tests build prompt.safetensors from ``tensors`` and hand those bytes to
``_prompt_from_safetensors``. A non-float array left all-zero never exercises a
non-uniform element.
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import test_properties as props


def test_int16_and_bool_tensors_are_filled_and_hold_one_other(monkeypatch):
    """int16 and bool arrays are filled with one in-range value and one different element."""
    real = props.st.sampled_from
    dtypes = ["float32", "float32", "float64", "float16", "int16", "bool"]

    def restricting(dtype):
        def fake(values):
            if list(values) == dtypes:
                return real([dtype])
            return real(values)

        return fake

    def check(dtype):
        monkeypatch.setattr(props.st, "sampled_from", restricting(dtype))

        @settings(max_examples=1, database=None, deadline=None, derandomize=True)
        @given(array=props.tensors(st.just((4,))))
        def one(array):
            assert array.dtype.name == dtype, array.dtype
            values, counts = np.unique(array, return_counts=True)
            assert len(values) == 2, array
            assert sorted(int(c) for c in counts) == [1, array.size - 1]
            if array.dtype.kind == "b":
                assert set(values.tolist()) <= {False, True}
            else:
                info = np.iinfo(array.dtype)
                assert info.min <= int(array.min()) and int(array.max()) <= info.max

        one()

    for dtype in ("int16", "bool"):
        check(dtype)
