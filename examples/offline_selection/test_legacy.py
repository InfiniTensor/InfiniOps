"""Checks for lifecycle-specific confirmation. No SDK or device required."""
import unittest

from run_legacy import paired


class LegacyMeasurements(unittest.TestCase):
    block = "Call 10 7 9 10\nMake 10 6 8 10\n"
    replay = "Graph 10 11 13 10\n"

    def test_shared_make_requires_both_paths(self):
        data = paired((self.block + self.replay) * 5, True)
        self.assertEqual(data, {"Call": [0.8] * 5, "Make": [1.2] * 5})
        self.assertEqual(paired(self.block * 5, False)["Make"], [0.7] * 5)

    def test_missing_or_invalid_samples_fail_closed(self):
        for log in (self.block * 5, (self.block + self.replay) * 4,
                    (self.block + self.replay) * 6,
                    (self.block + self.replay.replace("11", "nan")) * 5,
                    (self.block + self.replay.replace("11", "0")) * 5):
            with self.subTest(log=log), self.assertRaises(ValueError):
                paired(log, True)
