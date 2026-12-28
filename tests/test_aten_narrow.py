"""A partial precision failure must not be callable in a rebuilt ATen trial."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.narrow import narrow
from aten_pack.qualify import certify, checksum, _observations
from qualification_fixture import verified_report
from generate_contracts import generate
from runner_codegen import canonical_case_hash


class Narrow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name) / "trial"
        self.dst = self.src.parent / "new"
        self.spec = Path("contracts/functional/demo.json")
        self.suite = Path("suites/functional/demo.json")
        (self.src / self.spec.parent).mkdir(parents=True)
        (self.src / self.suite.parent).mkdir(parents=True)
        self.key = "infini.demo@1:Tensor.out"
        manifest = dict(trial=True, generated={"demo": "aten::demo(Tensor self) -> Tensor"},
                        device="ascend", torch="test", unavailable={},
                        precision={"demo": {"float16": "added", "bfloat16": "added"}})
        (self.src / "manifest.json").write_text(json.dumps(manifest))
        spec = dict(id="infini.demo", version=1, overload="Tensor.out", rule="demo_v1",
                    signature=[{"read": "input_self"}, {"write": "out0"}],
                    semantics="test", limits="dense", dtypes=["bfloat16", "float16", "float32"])
        (self.src / self.spec).write_text(json.dumps(spec))
        self.cases = [dict(name="dense", input_self=dict(dtype="float32")),
                      dict(name="overlap", expect_reject="contract"),
                      dict(name="dense_float16", input_self=dict(dtype="float16")),
                      dict(name="dense_bfloat16", input_self=dict(dtype="bfloat16"))]
        (self.src / self.suite).write_text(json.dumps(dict(contract=self.key, cases=self.cases)))
        self.evidence = self.measure(self.src, self.cases, "a" * 64)

    def measure(self, root, cases, sha):
        rows = [dict(record="run_manifest", explicit_stream=True)]
        for case in cases:
            status = "expected_rejection" if case.get("expect_reject") else "pass"
            for entry in ("provider", "functional_default"):
                failed = entry == "functional_default" and case["name"] == "dense_float16"
                rows.append(dict(device="ascend", entry=entry, case=self.key + "/" + case["name"],
                                 provider="aten." + self.key if entry == "provider" else "policy_default",
                                 case_hash=canonical_case_hash(self.key, case),
                                 status="fail" if failed else status, reason="golden mismatch" if failed else "",
                                 build_expected_sdk=dict(sha256=sha), synchronized_call_us=[1, 2, 3]))
        return verified_report(_observations(root, map(json.dumps, rows), "ascend", sha, "test"))

    def test_rebuild_rechecks_the_reduced_dtype_domain(self):
        narrow(self.src, self.evidence, self.dst)
        self.assertEqual(checksum(self.src), self.evidence["package"])
        manifest = json.loads((self.dst / "manifest.json").read_text())
        self.assertTrue(manifest["trial"])
        dropped = manifest["excluded_precision_cases"][self.key + "/dense_float16"]
        self.assertEqual(dropped["case_hash"], canonical_case_hash(self.key, self.cases[2]))
        self.assertEqual(dropped["reason"], "golden mismatch")
        retained = json.loads((self.dst / self.suite).read_text())["cases"]
        self.assertEqual(retained, self.cases[:2] + self.cases[3:])
        generate(self.dst / self.spec, self.dst.parent)
        header = (self.dst.parent / "demo.h").read_text()
        self.assertNotIn("DataType::kFloat16", header)
        self.assertIn("DataType::kBFloat16", header)
        self.assertIn("DataType::kFloat32", header)
        with self.assertRaises(ValueError):
            certify(self.dst, self.evidence)
        certify(self.dst, self.measure(self.dst, retained, "b" * 64))
        approved = json.loads((self.dst / "manifest.json").read_text())
        self.assertFalse(approved["trial"])
        self.assertEqual(approved["excluded_precision_cases"], manifest["excluded_precision_cases"])

    def test_refuse_stale_incomplete_or_unrelated_results(self):
        for bad in ({"package": "f" * 64}, {"device": "other"}, {"torch": "other"},
                    {"failed": {"demo": "base failure"}}, {"qualified": {}},
                    {"failed_precision": {}}, {"failed_precision": {"other": {}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                narrow(self.src, {**self.evidence, **bad}, self.dst)
            self.assertFalse(self.dst.exists())
        with self.assertRaises(ValueError):
            narrow(self.src, self.evidence, self.src / "nested")
        with self.assertRaises(FileExistsError):
            narrow(self.src, self.evidence, self.src)

    def test_preserve_required_result_and_index_types(self):
        suite = json.loads((self.src / self.suite).read_text())
        suite["cases"][0]["out0"] = [dict(dtype="int64"), dict(dtype="float16")]
        (self.src / self.suite).write_text(json.dumps(suite))
        evidence = self.measure(self.src, suite["cases"], "c" * 64)
        with self.assertRaisesRegex(ValueError, "retained fixture"):
            narrow(self.src, evidence, self.dst)
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
