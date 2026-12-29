"""`speed` on Miso: a pitch-preserving time-stretch after synthesis, on /synthesise and per streamed chunk.

The generator is a fake that yields a 220 Hz tone in uneven chunks, so nothing loads."""

import threading
import unittest
from unittest import mock

import numpy as np
from argus_cortex.limits import TimeStretcher, time_stretch
import torch

import miso_server as srv
from test_utterance_shaping import _Tokenizer

SR = srv.SAMPLE_RATE
TONE_HZ = 220.0


def _tone(n):
    t = np.arange(n) / SR
    return (0.3 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)


class _ToneGenerator:
    """Two seconds of tone; the stream yields it in uneven chunks."""

    _text_tokenizer = _Tokenizer()
    SIZES = (1920, 7680, 333, 19200, 3840, 15027)

    def __init__(self):
        audio = _tone(sum(self.SIZES))
        self.chunks = np.split(audio, np.cumsum(self.SIZES)[:-1])

    def generate(self, **kwargs):
        return torch.from_numpy(np.concatenate(self.chunks))

    def generate_stream(self, **kwargs):
        for c in self.chunks:
            yield torch.from_numpy(c)


def _both(speed):
    req = srv.SynthesiseRequest(text="hello there", speed=speed)
    with mock.patch.object(srv._mgr, "_generator", _ToneGenerator()), mock.patch.object(
        srv, "_resolve_context", return_value=(0, [], {})
    ):
        whole = srv._generate_audio(req)
        stream = np.concatenate(list(srv._generate_stream_chunks(req, threading.Event())))
    return whole, stream


def _peak_hz(audio):
    assert audio is not None and len(audio) > 0, "audio is empty"
    return float(np.fft.rfftfreq(audio.size, 1 / SR)[np.argmax(np.abs(np.fft.rfft(audio)))])


RAW = sum(_ToneGenerator.SIZES)


class EffectiveSpeedTest(unittest.TestCase):
    def test_unset_non_positive_and_non_finite_mean_one(self):
        for value in (None, 0, -1.0, float("nan"), float("inf"), float("-inf")):
            self.assertEqual(srv._effective_speed(value), 1.0, value)

    def test_the_contract_range_is_kept_and_the_rest_clamped(self):
        self.assertEqual((srv.SPEED_MIN, srv.SPEED_MAX), (0.7, 1.5))
        for value, want in ((0.7, 0.7), (1.0, 1.0), (1.2, 1.2), (1.5, 1.5), (0.1, 0.7), (3, 1.5)):
            self.assertEqual(srv._effective_speed(value), want, value)


class SpeedTest(unittest.TestCase):
    def test_speed_one_or_unset_is_byte_identical(self):
        base_whole, base_stream = _both(None)
        for speed in (1.0, 0, -2.0):
            whole, stream = _both(speed)
            self.assertEqual(whole.tobytes(), base_whole.tobytes(), speed)
            self.assertEqual(stream.tobytes(), base_stream.tobytes(), speed)
        self.assertEqual(base_whole.size, RAW)

    def test_faster_is_shorter_and_slower_is_longer(self):
        for speed in (1.5, 1.25, 0.7):
            whole, stream = _both(speed)
            self.assertEqual(whole.size, round(RAW / speed), speed)
            self.assertEqual(stream.size, whole.size, speed)

    def test_out_of_range_is_clamped(self):
        self.assertEqual(_both(3.0)[0].size, round(RAW / 1.5))
        self.assertEqual(_both(0.2)[0].size, round(RAW / 0.7))

    def test_pitch_is_kept(self):
        for speed in (0.7, 1.5):
            whole, _ = _both(speed)
            self.assertAlmostEqual(_peak_hz(whole), TONE_HZ, delta=2.0)

    def test_peak_hz_empty_audio(self):
        for empty in (np.array([], dtype=np.float32), [], None):
            with self.subTest(empty=empty):
                with self.assertRaisesRegex(AssertionError, "audio is empty"):
                    _peak_hz(empty)

    def test_stream_equals_whole_and_both_are_faded(self):
        for speed in (0.7, 1.3):
            whole, stream = _both(speed)
            np.testing.assert_array_equal(stream, whole)
            self.assertEqual(whole[0], 0.0)
            self.assertEqual(whole[-1], 0.0)

    def test_stretcher_output_does_not_depend_on_chunking(self):
        audio = _tone(SR)
        whole = time_stretch(audio, 1.3, SR)
        rng = np.random.default_rng(0)
        stretcher, parts, i = TimeStretcher(1.3, SR), [], 0
        while i < audio.size:
            n = int(rng.integers(1, 3000))
            parts.append(stretcher.push(audio[i : i + n]))
            i += n
        parts.append(stretcher.finish())
        np.testing.assert_array_equal(np.concatenate(parts), whole)

    def test_tiny_and_empty_clips(self):
        self.assertEqual(time_stretch(_tone(100), 1.5, SR).size, 67)
        self.assertEqual(time_stretch(_tone(0), 0.7, SR).size, 0)


class StretchCostTest(unittest.TestCase):
    """One push of a whole clip must copy the output buffers O(n) times, not once per 20 ms frame (O(n^2))."""

    def test_one_push_of_a_long_clip_copies_linearly(self):
        sr = 24000
        audio = np.sin(2 * np.pi * 220 * np.arange(60 * sr) / sr).astype(np.float32)  # 60 s

        for speed in (0.7, 1.5):
            stretcher = TimeStretcher(speed, sr)
            real_next = stretcher._next_frame
            reallocs = 0
            copied_samples = 0
            last_ptr = stretcher._out.ctypes.data

            def tracked_next():
                nonlocal reallocs, copied_samples, last_ptr
                advanced = real_next()
                ptr = stretcher._out.ctypes.data
                if ptr != last_ptr:
                    reallocs += 1
                    copied_samples += stretcher._out.size
                    last_ptr = ptr
                return advanced

            with mock.patch.object(stretcher, "_next_frame", tracked_next):
                out = np.concatenate([stretcher.push(audio), stretcher.finish()])
            self.assertEqual(out.size, round(audio.size / speed))
            # Geometric buffer growth reallocates O(log n) times and copies O(n) samples total, regardless of
            # whether growth uses np.concatenate, np.append, np.resize, or manual slice-and-copy. Growing by one
            # hop per frame (~3000 frames for 60 s) would reallocate thousands of times and copy >1000x out.size.
            self.assertLessEqual(reallocs, 32, (speed, reallocs))
            self.assertLess(copied_samples, 8 * out.size, (speed, copied_samples, out.size))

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
