"""`speed` on Qwen: a pitch-preserving time-stretch after synthesis, of the whole clip on /synthesise and of each
sentence on /synthesise/stream.

torch is stubbed and the model is a fake that renders a 220 Hz tone, so nothing loads."""

import asyncio
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import numpy as np  # noqa: E402
import tts_server  # noqa: E402
from argus_cortex.limits import TimeStretcher, time_stretch
from test_stream import S1, S2, S3, TEXT, Collector, _manager, _post  # noqa: E402

SR = 24000
TONE_HZ = 220.0
# Each sentence renders as two arrays (qwen-tts returns a list), 0.5 s and 0.25 s of tone.
PIECES = (12000, 6000)
RAW = sum(PIECES)


def _tone(n):
    t = np.arange(n) / SR
    return (0.3 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)


class ToneCustom:
    def __init__(self):
        self.texts = []

    def get_supported_speakers(self):
        return ["ryan"]

    def generate_custom_voice(self, **kw):
        self.texts.append(kw["text"])
        audio = _tone(RAW)
        return [audio[: PIECES[0]], audio[PIECES[0] :]], SR


def _peak_hz(audio):
    return float(np.fft.rfftfreq(audio.size, 1 / SR)[np.argmax(np.abs(np.fft.rfft(audio)))])


class EffectiveSpeedTest(unittest.TestCase):
    def test_unset_non_positive_and_non_finite_mean_one(self):
        for value in (None, 0, -1.0, float("nan"), float("inf"), float("-inf")):
            self.assertEqual(tts_server._effective_speed(value), 1.0, value)

    def test_the_contract_range_is_kept_and_the_rest_clamped(self):
        self.assertEqual((tts_server.SPEED_MIN, tts_server.SPEED_MAX), (0.7, 1.5))
        for value, want in ((0.7, 0.7), (1.0, 1.0), (1.2, 1.2), (1.5, 1.5), (0.1, 0.7), (3, 1.5)):
            self.assertEqual(tts_server._effective_speed(value), want, value)

    def test_speed_one_leaves_the_render_alone(self):
        render = mock.Mock()
        for value in (None, 1.0, 0):
            self.assertIs(tts_server._stretched(render, value), render)

    def test_empty_output_is_passed_through_for_to_pcm_to_report(self):
        render = tts_server._stretched(lambda text: ([], SR), 1.5)
        self.assertEqual(render("x"), ([], SR))


class _Patched(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.custom = ToneCustom()
        for name, value in (("_mgr", _manager(self.custom)), ("DEFAULT_SPEAKER", "")):
            p = mock.patch.object(tts_server, name, value)
            p.start()
            self.addCleanup(p.stop)


class SynthesiseSpeedTest(_Patched):
    async def _audio(self, speed):
        req = tts_server.SynthesiseRequest(text=S1, speaker="ryan", speed=speed)
        audio, rate = await tts_server._generate_audio(req)
        self.assertEqual(rate, SR)
        return audio

    async def test_speed_one_or_unset_is_byte_identical(self):
        base = await self._audio(None)
        self.assertEqual(base.tobytes(), _tone(RAW).astype("<f4").tobytes())
        for speed in (1.0, 0, -3.0):
            self.assertEqual((await self._audio(speed)).tobytes(), base.tobytes(), speed)

    async def test_faster_is_shorter_slower_is_longer_and_the_pitch_is_kept(self):
        for speed in (1.5, 1.25, 0.7):
            audio = await self._audio(speed)
            self.assertEqual(audio.size, round(RAW / speed), speed)
            self.assertEqual(audio.dtype, np.dtype("<f4"))
            self.assertAlmostEqual(_peak_hz(audio), TONE_HZ, delta=2.0)

    async def test_out_of_range_is_clamped(self):
        self.assertEqual((await self._audio(4.0)).size, round(RAW / 1.5))
        self.assertEqual((await self._audio(0.3)).size, round(RAW / 0.7))


class StreamSpeedTest(_Patched):
    async def _chunks(self, speed):
        out = Collector()
        await _post({"text": TEXT, "speaker": "ryan", "speed": speed}, out, asyncio.Event())
        self.assertEqual(out.status, 200)
        self.assertEqual(self.custom.texts[-3:], [S1, S2, S3])
        return out.samples()

    async def test_each_sentence_is_stretched(self):
        self.assertEqual([c.size for c in await self._chunks(None)], [RAW] * 3)
        self.assertEqual([c.size for c in await self._chunks(1.5)], [round(RAW / 1.5)] * 3)
        self.assertEqual([c.size for c in await self._chunks(0.7)], [round(RAW / 0.7)] * 3)

    async def test_speed_one_is_byte_identical(self):
        base = b"".join(c.tobytes() for c in await self._chunks(None))
        self.assertEqual(b"".join(c.tobytes() for c in await self._chunks(1.0)), base)


class StretchCostTest(unittest.TestCase):
    """One push of a whole clip must copy the output buffers O(n) times, not once per 20 ms frame (O(n^2))."""

    def test_one_push_of_a_long_clip_copies_linearly(self):
        sr = 24000
        audio = np.sin(2 * np.pi * 220 * np.arange(60 * sr) / sr).astype(np.float32)  # 60 s
        copied = []
        real = np.concatenate

        def counting(arrays, *args, **kwargs):
            result = real(arrays, *args, **kwargs)
            copied.append(result.size)
            return result

        for speed in (0.7, 1.5):
            copied.clear()
            with mock.patch.object(np, "concatenate", counting):
                stretcher = TimeStretcher(speed, sr)
                out = real([stretcher.push(audio), stretcher.finish()])
            self.assertEqual(out.size, round(audio.size / speed))
            # Input concatenation per push/finish plus geometric output growth: a few clip lengths, where growing by
            # one hop per frame copies about frames/2 clip lengths (thousands).
            self.assertLess(sum(copied), 12 * (audio.size + out.size), speed)

    def test_growth_does_not_change_the_output(self):
        sr = 24000
        rng = np.random.default_rng(0)
        audio = rng.standard_normal(3 * sr).astype(np.float32)
        whole = time_stretch(audio, 1.3, sr)
        stretcher = TimeStretcher(1.3, sr)
        parts = [stretcher.push(audio[i : i + 1999]) for i in range(0, audio.size, 1999)] + [stretcher.finish()]
        np.testing.assert_array_equal(np.concatenate(parts), whole)


if __name__ == "__main__":
    unittest.main()
