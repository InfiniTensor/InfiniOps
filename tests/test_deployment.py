"""Deterministic replay and budget checks, without a device or timing noise."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tuning import deploy
from tuning.legacy_table import encode, decode


class Deployment(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "eager.iot"
        self.hot, self.cold = [b.hex() for b in (b"cIOK1z", b"cIOK1a")]
        self.old = b"cIOK1previous".hex()
        self.trace = [f"IOT1 observed {key} 00" for key in (self.hot, self.cold, self.hot)]
        self.trace += [f"IOT1 candidate {key} alt" for key in (self.cold, self.hot)]
        self.time = 70
        self.calls = 0

    def sample(self, command, path, trace, expected, timeout):
        self.assertGreater(timeout, 0)
        self.calls += 1
        if path is None:
            return "ok", 100, self.trace
        _, _, table = decode(path.read_bytes())
        hits = [f"IOT1 selected {k} {v}" for k, v in table.items() if k != self.old]
        return "ok", 100 - (100 - self.time) * len(hits), hits

    def tune(self):
        with patch.object(deploy, "sample", self.sample):
            deploy.tune([], self.path, 1, max_trials=1)

    def test_hot_first_exact_keys_and_incremental_merge(self):
        self.path.write_bytes(encode((b"\0", {bytes.fromhex(self.old)}), {self.old: "prior"}))
        self.tune()
        self.assertEqual(self.calls, 11)
        self.assertEqual(decode(self.path.read_bytes())[2], {self.hot: "alt", self.old: "prior"})
        self.tune()
        self.assertEqual(decode(self.path.read_bytes())[2],
                         {self.hot: "alt", self.old: "prior", self.cold: "alt"})
        self.tune()
        self.assertEqual(self.calls, 23)

    def test_calibration_replays_only_the_benchmark(self):
        args = ["run", "--dir", str(self.path.parent), "--calibrate", "bench",
                "--max-trials", "1", "--", "train", "--steps", "1"]
        with patch.object(deploy, "sample", side_effect=self.sample) as sample, \
             patch.object(subprocess, "call", return_value=7) as launch:
            self.assertEqual(deploy.main(args), 7)
            self.assertEqual(sample.call_count, 11)
            self.assertTrue(all(call.args[0] == ["bench"] for call in sample.call_args_list))
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], ["train", "--steps", "1"])
            env = launch.call_args.kwargs["env"]
            self.assertEqual(Path(env["INFINIOPS_TUNING_PROFILE"]), self.path.resolve())
            self.assertIn("INFINIOPS_TUNING_SHA256", env)
        saved = self.path.read_bytes()
        with patch.object(deploy, "sample", side_effect=ValueError("wrong digest")), \
             patch.object(subprocess, "call", return_value=0) as launch:
            self.assertEqual(deploy.main(args), 0)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.kwargs["env"]["INFINIOPS_TUNING_PROFILE"], "off")
        self.assertEqual(self.path.read_bytes(), saved)

    def test_noise_and_timeouts_do_not_publish(self):
        self.time = 99
        self.tune()
        self.assertFalse(self.path.exists())
        with patch.object(deploy, "sample", side_effect=subprocess.TimeoutExpired("test", 1)):
            self.assertEqual(deploy.main(["tune", "--dir", str(self.path.parent), "--", "test"]), 124)
        self.assertFalse(self.path.exists())

    def test_invalid_profile_and_wrong_target_are_preserved(self):
        correct = encode((b"other", {bytes.fromhex(self.old)}), {self.old: "prior"})
        for data in (correct, correct[:-1], correct + b"extra", b""):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                self.tune()
            self.assertEqual(self.path.read_bytes(), data)

    def test_eager_cannot_promote_graph_record(self):
        self.trace = [line.replace("63494f", "43494f") for line in self.trace]
        self.tune()
        self.assertEqual(self.calls, 1)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
