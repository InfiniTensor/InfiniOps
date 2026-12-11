import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import assess_ascend_published_performance as assessment


class AscendAssessmentOutputTests(unittest.TestCase):
    def test_extended_calibration_preserves_initial_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            statistics = root / "statistics.py"
            statistics.write_text(
                "def assess(document):\n"
                "    return {'status': 'PASS', 'pairs': len(document['samples']['decode_ns'])}\n",
                encoding="utf-8",
            )
            (root / "plan.json").write_text(json.dumps({
                "statistics_sha256": assessment.sha256(statistics),
                "aa_initial_pairs": 30,
                "aa_extension_total_pairs": 120,
                "artifacts": {
                    "baseline": {"wheel_sha256": "old"},
                    "candidate": {"wheel_sha256": "new"},
                },
                "metrics": {"decode_ns": {"direction": "lower", "class": "stable"}},
                "family_confidence": 0.95,
            }), encoding="utf-8")
            names = ("correctness-reference.json", "aa-assessment-input.json", "aa-assessment.json")
            command = ["assess", str(root), "--statistics", str(statistics), "--pairs"]
            reference = [{"steps": [1]}]
            extended = root / "extended"
            with mock.patch.object(assessment, "paired_samples", side_effect=[
                ({"decode_ns": [1] * 30}, reference),
                ({"decode_ns": [1] * 120}, reference),
            ]) as paired:
                with mock.patch("sys.argv", command + ["30"]):
                    self.assertEqual(assessment.main(), 0)
                initial = {name: (root / name).read_bytes() for name in names}
                with mock.patch("sys.argv", command + ["120", "--output-dir", str(extended)]):
                    self.assertEqual(assessment.main(), 0)
                self.assertEqual([call.args[0] for call in paired.call_args_list], [root, root])
            self.assertEqual({name: (root / name).read_bytes() for name in names}, initial)
            self.assertEqual(assessment.read(extended / names[0]), reference)
            self.assertEqual(len(assessment.read(extended / names[1])["samples"]["decode_ns"]), 120)
            self.assertEqual(assessment.read(extended / names[2])["pairs"], 120)
