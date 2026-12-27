"""Generator audio tensors become 1-D float32 numpy arrays, including bfloat16."""

import numpy as np
import torch

import miso_server as srv


def test_bfloat16_audio_converts_to_float32():
    audio = torch.tensor([0.5, -0.25, 0.0, 1.0], dtype=torch.bfloat16)
    out = srv._to_numpy_audio(audio)
    assert out.dtype == np.float32
    assert out.shape == (4,)
    np.testing.assert_allclose(out, [0.5, -0.25, 0.0, 1.0], atol=1e-2)


def test_float32_audio_still_converts():
    audio = torch.tensor([[0.25, -0.5]], dtype=torch.float32)
    out = srv._to_numpy_audio(audio)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([0.25, -0.5], dtype=np.float32))
