"""Acceptance criteria for generated functional providers (no GPU required)."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.qualify import evaluate, joint_log
from runner_codegen import canonical_case_hash


class Qualification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "manifest.json").write_text(json.dumps({"device": "ascend", "torch": "test",
                                                           "generated": {"demo": "aten::demo(Tensor self) -> Tensor"}, "unavailable": {}}))
        folder = self.root / "suites/functional"
        folder.mkdir(parents=True)
        contract = "infini.demo@1:Tensor.out"
        cases = [{"name": "ok"}, {"name": "bad", "expect_reject": "contract"}]
        (folder / "demo.json").write_text(json.dumps(dict(contract=contract, cases=cases)))
        self.rows = [dict(record="run_manifest", explicit_stream=True)]
        for case, status in zip(cases, ("pass", "expected_rejection")):
            for entry in ("provider", "functional_default"):
                self.rows.append(dict(status=status, entry=entry, device="ascend",
                                      case=contract + "/" + case["name"],
                                      case_hash=canonical_case_hash(contract, case),
                                      provider="aten." + contract, build_expected_sdk={"sha256": "lib"},
                                      synchronized_call_us=[3., 1., 2.]))

    def check(self, rows):
        return evaluate(self.root, map(json.dumps, rows), "ascend", "lib", "test")

    def test_joint_provider_isolation(self):
        rows = copy.deepcopy(self.rows)
        cases = {r["case"]: r["case_hash"] for r in rows[1:]}
        rows[0].update(required_selected=[dict(case=k, case_hash=v) for k, v in cases.items()],
                       selected_cases=2, required_selected_cases=2)
        for r in rows[1:]:
            if r["entry"] == "functional_default":
                r.update(provider="policy_default", synchronized_functional_us=[4., 3., 1.])
        rows.append(dict(rows[1], provider="other.valid"))
        rows.append(dict(record="run_summary", status="development_pass", selected_cases=2,
                         executed_invocations=3, expected_rejections=2, unsupported_cases=0))

        def check(data):
            return evaluate(self.root, joint_log(map(json.dumps, data), "ascend", "lib"),
                            "ascend", "lib", "test")

        self.assertIn("demo", check(rows)["qualified"])
        early_reject = copy.deepcopy(rows)
        early_reject[4]["provider"] = ""
        self.assertIn("demo", check(early_reject)["qualified"])
        alternate = copy.deepcopy(rows)
        alternate[1]["provider"] = "another.valid"
        self.assertIn("demo", check(alternate)["failed"])
        for i, change in [(-1, {"executed_invocations": 2}), (-2, {"status": "failed"}),
                          (-2, {"case_hash": "other"}), (-2, {"provider": rows[1]["provider"]}),
                          (2, {"synchronized_functional_us": []})]:
            bad = copy.deepcopy(rows)
            bad[i].update(change)
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(rows[:-1])

    def test_all_paths_required(self):
        result = self.check(self.rows)
        self.assertEqual(result["qualified"]["demo"]["median_us"], 2.)
        for i in range(1, len(self.rows)):
            self.assertIn("demo", self.check(self.rows[:i] + self.rows[i + 1:])["failed"])

    def test_incorrect_identities(self):
        for field, value in (("device", "cpu"), ("provider", "portable"),
                             ("case_hash", ""), ("build_expected_sdk", {"sha256": "other"})):
            rows = copy.deepcopy(self.rows)
            rows[1][field] = value
            with self.assertRaises(ValueError):
                self.check(rows)
        self.rows[0]["explicit_stream"] = False
        with self.assertRaises(ValueError):
            self.check(self.rows)

    def test_target_identity(self):
        for device, sdk in [("cpu", "test"), ("ascend", "other")]:
            with self.assertRaisesRegex(ValueError, "target"):
                evaluate(self.root, map(json.dumps, self.rows), device, "lib", sdk)

    def test_precision_is_independent(self):
        manifest = self.root / "manifest.json"
        data = json.loads(manifest.read_text())
        data["precision"] = {"demo": {"float16": "added"}}
        manifest.write_text(json.dumps(data))
        path = self.root / "suites/functional/demo.json"
        suite = json.loads(path.read_text())
        extra = {"name": "dense_float16"}
        suite["cases"].append(extra)
        path.write_text(json.dumps(suite))
        for original in self.rows[1:3]:
            result = self.check(self.rows)
            self.assertIn("demo", result["qualified"])
            self.assertIn("float16", result["failed_precision"]["demo"])
            self.rows.append(dict(original, case=suite["contract"] + "/dense_float16",
                                  case_hash=canonical_case_hash(suite["contract"], extra)))
        result = self.check(self.rows)
        self.assertFalse(result["failed_precision"])
        self.assertEqual(len(result["qualified"]["demo"]["cases"]), 2)
        self.rows[-1]["status"] = "failed"
        result = self.check(self.rows)
        self.assertIn("demo", result["qualified"])
        self.assertIn("float16", result["failed_precision"]["demo"])

    def test_missing_nested_autograd(self):
        manifest = self.root / "manifest.json"
        data = json.loads(manifest.read_text())
        data["vjp"] = ["demo"]
        manifest.write_text(json.dumps(data))
        lines = list(map(json.dumps, self.rows))
        lines.append("Warning: npu::npu_format_cast: an autograd kernel was not registered")
        with self.assertRaisesRegex(ValueError, "unattributed missing autograd"):
            evaluate(self.root, lines, "ascend", "lib", "test")
        result = evaluate(self.root, lines, "ascend", "lib", "test", {"npu::npu_format_cast": ["demo"]})
        self.assertIn("missing autograd kernel", result["failed"]["demo"])

    def test_warning_overrides_numeric_success(self):
        log = [json.dumps(row) for row in self.rows]
        log.append("Warning: aten::demo will fallback to run on the CPU")
        result = evaluate(self.root, log, "ascend", "lib", "test")
        self.assertIn("demo", result["failed"])
        log.append("Warning: unknown operation falling back to CPU")
        with self.assertRaises(ValueError):
            evaluate(self.root, log, "ascend", "lib", "test")

    def test_unsupported_is_not_a_pass(self):
        self.rows[1].pop("entry")
        self.rows[1].update(status="not_qualified", reason="unsupported")
        self.assertEqual(self.check(self.rows)["failed"]["demo"], "unsupported")

    def test_no_silent_retry(self):
        with self.assertRaises(ValueError):
            self.check(self.rows + [self.rows[1]])
        for times in ([], [1, 2], [0, 1, 2], [1, float("nan"), 2]):
            self.rows[1]["synchronized_call_us"] = times
            self.assertIn("demo", self.check(self.rows)["failed"])


if __name__ == "__main__":
    unittest.main()
