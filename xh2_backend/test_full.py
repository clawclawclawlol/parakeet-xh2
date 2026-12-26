"""Fast host regression checks for the fixed Parakeet path."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from . import decoder
from .features import _spectral_inputs
from .runtime import XH2Program


class TestFull(unittest.TestCase):
    def test_external_weights(self):
        events = []
        manager = SimpleNamespace(close=lambda: events.append("free"))
        package = SimpleNamespace(install=lambda obj: events.append(("install", obj)),
                                  close=lambda: events.append("unmap"))
        model = SimpleNamespace(get_num_inputs=lambda: 0, get_num_outputs=lambda: 0,
                                close=lambda: events.append("unload"))
        runtime = SimpleNamespace(is_device_present=lambda: True, DeviceTensor=object,
                                  WeightManager=lambda: manager, WeightPackage=lambda p: package,
                                  Option=lambda m: m, load=lambda p, m: events.append(("load", m)) or model)
        with patch.dict("sys.modules", tiiny_runtime=runtime):
            with XH2Program("encoder_graph.strip.hmm") as program:
                self.assertIs(program._manager, manager)
            program.close()
        self.assertEqual(events, [("install", manager), "unmap", ("load", manager), "unload", "free"])

    def test_loop_boundary_and_guard(self):
        raw = np.zeros(decoder.LOOP_SHAPE, dtype=np.int32)
        words = raw.ravel()
        words[:2] = 680, 68
        words[2:682] = decoder.BLANK
        words[11:682:10] = 17
        trace, stats = [], {}
        self.assertEqual(decoder.unpack_loop(raw, trace=trace, stats=stats), [17] * 68)
        self.assertEqual(trace[:10], [(decoder.BLANK, 0)] * 9 + [(17, 0)])
        self.assertEqual(stats["decisions"], 680)
        self.assertEqual(stats["dispatches"], 1)
        self.assertEqual(stats["uploads"], 0)

    def test_predictor_reuse_counts(self):
        raw = np.zeros(decoder.LOOP_SHAPE, dtype=np.int32)
        words = raw.ravel()
        words[:2] = 17, 68
        words[2:19] = (4 << 16) | decoder.BLANK
        stats = {}
        decoder.unpack_loop(raw, stats=stats, reuse_predictor=True)
        self.assertEqual(stats["predictions"], 1)
        words[3] = words[18] = (4 << 16) | 42
        self.assertEqual(decoder.unpack_loop(raw, stats=stats, reuse_predictor=True), [42, 42])
        self.assertEqual(stats["predictions"], 2)
        decoder.unpack_loop(raw, stats=stats)
        self.assertEqual(stats["predictions"], 17)

    def test_loop_invalid_trace(self):
        raw = np.zeros(decoder.LOOP_SHAPE, dtype=np.int32)
        words = raw.ravel()
        words[:2] = 17, 68
        words[2:20] = (4 << 16) | decoder.BLANK
        self.assertEqual(decoder.unpack_loop(raw), [])
        for i, bad in [(0, 0), (0, 681), (0, 18), (0, 16), (1, 69),
                       (2, 5 << 16), (2, -1), (2, decoder.BLANK + 1)]:
            copy = raw.copy()
            copy.ravel()[i] = bad
            with self.assertRaises(RuntimeError):
                decoder.unpack_loop(copy)
        with self.assertRaises(ValueError):
            decoder.unpack_loop(raw.astype(np.float32))

    def test_spectral_bin_gather(self):
        rng = np.random.default_rng(42)
        audio = rng.normal(0, 0.01, 86699).astype(np.float32)
        indices = rng.integers(0, 257, size=(128, 12))
        window = np.hanning(400).astype(np.float32)
        result = _spectral_inputs(audio, window, indices)
        bins = _spectral_inputs(audio, window, np.arange(257))
        compact = _spectral_inputs(audio, window, None)
        np.testing.assert_array_equal(compact, bins[:, :, :256])
        self.assertTrue(compact.flags.c_contiguous)
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_array_equal(result, bins[:, :, indices])

    def test_fixed_length(self):
        with self.assertRaises(ValueError):
            _spectral_inputs(np.zeros(540 * 160), np.zeros(400), np.zeros((128, 12), dtype=int))

    def test_fused_blank_replays_predictor_and_token_commits(self):
        embeddings = np.zeros((decoder.BLANK+1, 640), np.float16)
        embeddings[7] = 3
        inputs = []
        class Step:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def run(self, value):
                inputs.append(value.copy())
                k = len(inputs)
                result = np.zeros((1, 1, 2560 + decoder.BLANK + 6), np.float16)
                result[..., :2560] = k
                result[..., 2560 + (7 if k == 2 else decoder.BLANK)] = 1
                result[..., 2560 + decoder.BLANK + 2] = 1
                return result,

        frames = np.ones((1, 75, 640), dtype=np.float16)
        frames[:, 1] = 2
        with patch.object(decoder, "XH2Program", return_value=Step()), patch.object(np, "load", return_value=embeddings):
            with decoder.open_decoder(Path("."), projected=True, fused=True) as decode:
                self.assertEqual(decode(frames, 3), [7])
        self.assertEqual(len(inputs), 3)
        np.testing.assert_array_equal(inputs[1][..., :3200], inputs[0][..., :3200])
        np.testing.assert_array_equal(inputs[1][..., 3200:], 2)
        np.testing.assert_array_equal(inputs[2][..., :640], 3)
        np.testing.assert_array_equal(inputs[2][..., 640:3200], 2)

    def test_decoder_reset_and_zero_skip(self):
        embedding = np.zeros((decoder.BLANK+1, 640), dtype=np.float16)
        inputs = []

        class Fake:
            def __init__(self, path):
                self.name = path.stem

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def run(self, x):
                if self.name == "decoder-predict":
                    inputs.append(x.copy())
                    return (x + 1,)
                self_logits = np.zeros(decoder.BLANK + 6, dtype=np.float16)
                self_logits[7] = 2
                return (self_logits,)

        with patch.object(decoder, "XH2Program", Fake), patch.object(np, "load", return_value=embedding):
            with decoder.open_decoder(Path("."), projected=True) as decode:
                for _ in range(2):
                    self.assertEqual(decode(np.zeros((1, 75, 640), np.float16), 1), [7] * 10)
        self.assertEqual(len(inputs), 20)
        np.testing.assert_array_equal(inputs[0], inputs[10])
        self.assertGreater(inputs[9].max(), 0)


if __name__ == "__main__":
    unittest.main()
