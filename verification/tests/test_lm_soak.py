"""Soak evidence requires continuous replay and matching deterministic tokens."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


tool = Path(__file__).resolve().parents[1] / "tools" / "validate_lm_soak.py"
spec = importlib.util.spec_from_file_location("soak_test_subject", tool)
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


class SoakReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_full_duration_and_replays_each_wave(self):
        times = iter((0, 1, 5, 10))
        samples = []
        waves = [[(17, 2)], [(255, 1), (257, 1)]]
        engine = SimpleNamespace(is_healthy=lambda: True)

        async def next_wave(_, wave, label):
            return [[length] * limit for length, limit in wave]

        result = await soak.sustain(engine, waves, 10, None, next_wave,
                                    lambda *args: samples.append(args), interval=5, clock=lambda: next(times))
        self.assertEqual(result["cycles"], 3)
        self.assertEqual(result["elapsed_s"], 10)
        self.assertEqual(result["requests"], 9)
        self.assertEqual(result["output_tokens"], 12)
        self.assertEqual(samples, [("warm", 0, 0, 0), ("running", 5, 6, 8), ("complete", 10, 9, 12)])

    async def test_does_not_accept_a_different_baseline_oracle(self):
        async def next_wave(_, wave, label):
            return [[2]]

        with self.assertRaisesRegex(RuntimeError, "differs from the baseline"):
            await soak.sustain(None, [[(17, 1)]], 2, [[[1]]], next_wave, lambda *_: None)

    async def test_rejects_drift_after_warmup(self):
        async def next_wave(_, wave, label):
            return [[1 if label.startswith("warm") else 2]]

        with self.assertRaisesRegex(RuntimeError, "output or engine health changed"):
            await soak.sustain(None, [[(17, 1)]], 2, None, next_wave, lambda *_: None)
