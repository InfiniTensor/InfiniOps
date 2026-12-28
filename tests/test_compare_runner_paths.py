import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_runner_paths import paired


class Comparison(unittest.TestCase):
    def setUp(self):
        common = dict(device="ascend", device_index=0, build_expected_sdk=dict(sha256="abc"),
                      case="example", case_hash="test", status="pass")
        self.rows = [dict(record="run_manifest", explicit_stream=True),
                     dict(common, entry="provider", provider="impl", synchronized_call_us=[10] * 7),
                     dict(common, entry="functional_default", synchronized_functional_us=[12] * 7)]

    def report(self):
        return list(paired(map(json.dumps, self.rows)))

    def test_same_session(self):
        result, = self.report()
        self.assertEqual((result["difference_us"], result["difference_pct"]), (2, 20))
        self.rows.append(dict(self.rows[1], provider="other"))
        self.assertEqual([x["timed_providers"] for x in self.report()], [2, 2])

    def test_mismatch(self):
        for mutation in (dict(case_hash="changed"), dict(device_index=1),
                         dict(synchronized_call_us=[float("nan")] * 7)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.rows[1] = dict(self.rows[1], **mutation)
                self.report()
            self.setUp()

    def test_duplicate(self):
        self.rows.append(self.rows[1])
        with self.assertRaises(ValueError):
            self.report()


if __name__ == "__main__":
    unittest.main()
