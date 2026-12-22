"""Generator edge cases: an utterance that ends on its first frame, checkpoints
that are pickles, and backbone configs that must not drop attention weights."""

import os
import pickle
import tempfile
import unittest
from unittest import mock

import torch

import generator as gen_mod
import models
from test_utterance_shaping import K, _stub_generator


class _EosFirstModel:
    def reset_caches(self):
        pass

    def generate_frame(self, tokens, mask, pos, temperature, topk):
        return torch.zeros(1, K, dtype=torch.long)


class EmptyGenerationTest(unittest.TestCase):
    def test_eos_on_first_frame_returns_empty_clip(self):
        gen = _stub_generator()
        gen._model = _EosFirstModel()
        audio = gen.generate("...", 0, [], max_audio_length_ms=2000)
        self.assertEqual(tuple(audio.shape), (0,))
        self.assertEqual(list(gen.generate_stream("...", 0, [], max_audio_length_ms=2000)), [])

    def test_budget_under_one_frame_returns_empty_clip(self):
        gen = _stub_generator()
        audio = gen.generate("hi", 0, [], max_audio_length_ms=40)
        self.assertEqual(tuple(audio.shape), (0,))


_ran: list[str] = []


def _payload(marker: str) -> None:
    _ran.append(marker)


class _Boom:
    def __reduce__(self):
        return (_payload, ("pwned",))


class _TinyModel(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))


class CheckpointLoadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(gen_mod, "Model", _TinyModel)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_pickled_checkpoint_cannot_run_code(self):
        path = os.path.join(self.tmp.name, "model.pt")
        with open(path, "wb") as f:
            pickle.dump({"w": _Boom()}, f)  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it is never loaded
        _ran.clear()
        # torch.load(weights_only=True) refuses the unknown global: that refusal, not some other failure, is the guard.
        with self.assertRaisesRegex(pickle.UnpicklingError, "Weights only load failed"):
            gen_mod._load_model(path, None, device="cpu", dtype=torch.float32)
        self.assertEqual(_ran, [])

    def test_plain_tensor_checkpoint_still_loads(self):
        path = os.path.join(self.tmp.name, "model.pt")
        torch.save({"state_dict": {"module.w": torch.ones(2)}}, path)
        model = gen_mod._load_model(path, None, device="cpu", dtype=torch.float32)
        self.assertEqual(model.w.tolist(), [1.0, 1.0])
        self.assertFalse(model.training)


class SampleTopkBoundsTest(unittest.TestCase):
    def test_topk_outside_vocab_is_clamped(self):
        logits = torch.tensor([[1.0, 2.0, 0.5, 0.25]])
        vocab = logits.size(-1)
        torch.manual_seed(0)
        oversized = models.sample_topk(logits, 10_000, 1.0)
        torch.manual_seed(0)
        full = models.sample_topk(logits, vocab, 1.0)
        self.assertEqual(oversized.tolist(), full.tolist())
        self.assertTrue(0 <= oversized.item() < vocab)

    def test_nonpositive_topk_does_not_force_greedy(self):
        """0 and negative disable top-k. 1 stays greedy. A k past the vocab is clamped, not a crash."""
        logits = torch.tensor([[0.0, 0.5, 0.0, -0.5]])
        vocab = logits.size(-1)
        argmax = int(logits.argmax())

        def draw(topk, seed):
            torch.manual_seed(seed)
            sample = models.sample_topk(logits, topk, 1.0)
            token = int(sample.item())
            self.assertTrue(0 <= token < vocab)
            return token

        self.assertEqual([draw(1, seed) for seed in range(8)], [argmax] * 8)

        unfiltered = [draw(vocab, seed) for seed in range(32)]
        self.assertTrue(any(token != argmax for token in unfiltered))
        for disabled in (0, -1):
            drawn = [draw(disabled, seed) for seed in range(32)]
            # Filtering is off, so this is the full distribution, not argmax-only.
            self.assertEqual(drawn, unfiltered)
            self.assertNotEqual(set(drawn), {argmax})

        self.assertEqual([draw(10_000, seed) for seed in range(8)], [draw(vocab, seed) for seed in range(8)])


class SampleTopkFiniteTest(unittest.TestCase):
    def test_non_finite_logits_raise_before_sampling(self):
        # A NaN logit compares false, so the mask used to keep it and the sampler
        # received NaN probabilities. The guard is debug-only: it syncs CUDA.
        previous = getattr(models, "_CHECK_FINITE_LOGITS", None)
        models._CHECK_FINITE_LOGITS = True
        try:
            for dtype in (torch.float32, torch.float16):
                base = torch.tensor([[1.0, 3.0, 0.5, -1.0]], dtype=dtype)
                for bad in (float("nan"), float("inf"), float("-inf")):
                    logits = base.clone()
                    logits[0, 1] = bad
                    with self.assertRaisesRegex(RuntimeError, "non-finite logits"):
                        models.sample_topk(logits, 2, 1.0)
            # Finite logits that the temperature division pushes past fp16's range: the guard ran before the
            # division, so these reached the sampler as inf.
            logits = torch.tensor([[60000.0, 3.0, 0.5, -1.0]], dtype=torch.float16)
            with self.assertRaisesRegex(RuntimeError, "non-finite logits"):
                models.sample_topk(logits, 2, 0.1)
        finally:
            if previous is None:
                del models._CHECK_FINITE_LOGITS
            else:
                models._CHECK_FINITE_LOGITS = previous

    def test_a_temperature_that_is_not_positive_is_refused(self):
        logits = torch.tensor([[1.0, 3.0, 0.5, -1.0]])
        for temperature in (0, 0.0, -1.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "temperature must be greater than 0"):
                models.sample_topk(logits, 2, temperature)
        self.assertEqual(models.sample_topk(logits, 1, 0.1).item(), 1)

    def test_hot_path_skips_syncing_finite_check(self):
        # generate/generate_stream -> generate_frame calls sample_topk once per codebook.
        # bool(isfinite().all()) would stall the GPU stream on every one of those steps.
        previous = getattr(models, "_CHECK_FINITE_LOGITS", False)
        models._CHECK_FINITE_LOGITS = False
        try:
            logits = torch.tensor([[1.0, 3.0, 0.5, -1.0]])
            real_isfinite = torch.isfinite
            with mock.patch.object(models.torch, "isfinite", wraps=real_isfinite) as isfinite:
                token = models.sample_topk(logits, 2, 1.0)
            self.assertFalse(isfinite.called)
            self.assertEqual(tuple(token.shape), (1, 1))

            poisoned = logits.clone()
            poisoned[0, 1] = float("nan")
            with mock.patch.object(models.torch, "isfinite", wraps=real_isfinite) as isfinite:
                poisoned_token = models.sample_topk(poisoned, 2, 1.0)
            self.assertFalse(isfinite.called)
            self.assertEqual(tuple(poisoned_token.shape), (1, 1))
        finally:
            models._CHECK_FINITE_LOGITS = previous


class BackboneConfigTest(unittest.TestCase):
    def test_no_attention_dropout(self):
        for name, build in models.FLAVORS.items():
            with mock.patch.object(models.llama3_2, "llama3_2") as llama:
                build()
            self.assertEqual(llama.call_args.kwargs["attn_dropout"], 0.0, name)


if __name__ == "__main__":
    unittest.main()
