"""Policy candidates need intact same-device evidence and a successful joint run."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.defaults import propose


class Defaults(unittest.TestCase):
    def setUp(self):
        self.key = "infini.demo@1:Tensor.out"
        self.aten = "aten." + self.key
        self.library = "a" * 64
        self.old = []
        self.rows = []
        for case in ("base", "wide"):
            for entry in ("provider", "functional_default"):
                self.old.append(dict(device="metax", case=self.key + "/" + case, entry=entry,
                                     case_hash="b" * 64, library="c" * 64, status="pass"))
            self.add(case, self.aten, 10)
            self.add(case, "native", 5)

    def add(self, case, provider, latency):
        public = provider == "policy_default"
        self.rows.append(dict(case=self.key + "/" + case, case_hash="b" * 64,
                              device="metax", build_expected_sdk=dict(sha256=self.library),
                              provider=provider, entry="functional_default" if public else "provider",
                              synchronized_call_us=[latency] * 3, synchronized_functional_us=[latency] * 3,
                              status="pass"))

    def evaluate(self, policies=(), truncate=False):
        required = {r["case"]: r["case_hash"] for r in self.rows}
        manifest = dict(record="run_manifest", explicit_stream=True, selected_cases=len(required),
                        required_selected_cases=len(required),
                        required_selected=[dict(case=k, case_hash=v) for k, v in required.items()])
        summary = dict(record="run_summary", status="development_pass", selected_cases=len(required),
                       expected_rejections=0, unsupported_cases=0, executed_invocations=len(self.rows))
        result = propose(self.old, map(json.dumps, [manifest, *self.rows] + ([] if truncate else [summary])),
                         "metax", self.library, policies)
        package, report = result
        self.assertEqual(package["defaults"], {})
        self.assertTrue(report["candidate_only"])
        return package["fallback_device_defaults"]["metax"], report["gaps"]

    def test_prefer_broader_domain_then_relative_latency(self):
        self.assertEqual(self.evaluate()[0], {self.key: "native"})
        self.add("extra", self.aten, 11)
        self.add("extra", "partial", 1)
        self.add("base", "partial", 1)
        choices, gaps = self.evaluate()
        self.assertEqual(choices, {self.key: self.aten})
        rank = gaps[self.key]["ranking"]
        self.assertEqual([p["provider"] for p in rank], [self.aten, "native"])
        self.assertEqual([p["relative_median"] for p in rank], [2, 1])

    def test_tie_break_independent_of_order(self):
        for case in ("base", "wide"):
            self.add(case, "another", 5)
        before = self.evaluate()
        self.rows.reverse()
        self.assertEqual(before, self.evaluate())
        self.assertEqual(before[0], {self.key: "another"})

    def test_existing_default_and_explicit_policy_are_reserved(self):
        for policy in [dict(defaults={self.key: "declared"}),
                       dict(defaults={}, device_defaults={"metax": {self.key: "declared"}}),
                       dict(defaults={}, fallback_device_defaults={"metax": {self.key: "declared"}})]:
            self.assertEqual(self.evaluate([policy])[0], {})
        self.add("wide", "policy_default", 10)
        choices, gaps = self.evaluate()
        self.assertFalse(choices)
        self.assertIn("existing_functional_path", gaps[self.key]["blocked_by"])
        self.add("base", "policy_default", 10)
        self.assertEqual(self.evaluate(), ({}, {}))
        for row in self.rows:
            if row["case"].endswith("/base"):
                row["case_hash"] = "e" * 64
        choices, gaps = self.evaluate()
        self.assertFalse(choices)
        self.assertEqual(gaps[self.key]["changed_fingerprints"], [self.key + "/base"])
        self.assertFalse(gaps[self.key]["missing_defaults"])

    def test_previous_and_current_aten_identity(self):
        for change in ({"device": "ascend"}, {"provider": "foreign"}, {"case_hash": "f" * 64},
                       {"library": "e" * 64}):
            with self.subTest(change=change):
                original = self.old[0]
                self.old[0] = {**original, **change}
                self.assertEqual(self.evaluate()[0], {})
                self.old[0] = original
        self.rows[0]["provider"] = "foreign"
        self.assertEqual(self.evaluate()[0], {})

    def test_provider_only_does_not_create_a_default(self):
        pair = [dict(r, case=r["case"].replace("demo", "other")) for r in self.old]
        self.old = [r for r in self.old if r["entry"] == "provider"] + pair
        choices, gaps = self.evaluate()
        self.assertFalse(choices)
        self.assertNotIn(self.key, gaps)

    def test_failed_or_incomplete_run_cannot_suggest_a_fallback(self):
        with self.assertRaises(ValueError):
            self.evaluate(truncate=True)
        self.rows[1]["status"] = "fail"
        with self.assertRaisesRegex(ValueError, "failed joint"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
