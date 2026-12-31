"""Generated package audits run offline and leave every source artifact intact."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from aten_marlin_pack.generate import generate
from aten_pack.qualify import checksum
from check_generated_packages import audit, compare, interface_fingerprint, main, relation_coverage
from aten_pack import metadata
from aten_pack.samples import merge
from generate_suites import check_tensor, emit_tensor_cases


class RelativeTolerance(unittest.TestCase):
    def test_floating_output_codegen(self):
        spec = dict(tensors=[dict(name="out", access="write")], attributes=[],
                    cpp_name="Example", functional_name="example")
        for dtype in ("float16", "bfloat16", "float32", "float64"):
            output = dict(dtype=dtype, shape=[2], values=[0, 0], expected=[-1024, 0], atol=0)
            for rtol in (None, 0, 1e-6):
                with self.subTest(dtype=dtype, rtol=rtol):
                    entry = output if rtol is None else dict(output, rtol=rtol)
                    check_tensor(entry, True, [dtype])
                    body = emit_tensor_cases(spec, dict(out=entry, attributes={}), None,
                                             runner_mode=True, portable=True)
                    if rtol is None:
                        self.assertNotIn("1e-06f", body)
                    else:
                        # The relative tolerance follows the unsigned storage fields.
                        self.assertIn("{}, {}, " + repr(float(rtol)) + "f}}", body)

    def test_invalid_relative_tolerances(self):
        tensor = dict(shape=[1], values=[0])
        for invalid in (-1e-6, float("inf"), float("-inf"), float("nan"), True, "1e-6"):
            with self.subTest(rtol=invalid), self.assertRaises(ValueError):
                check_tensor(dict(tensor, expected=[1], rtol=invalid), True, ["float32"])
        for dtype in ("int32", "uint64", "bool"):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                check_tensor(dict(tensor, dtype=dtype, expected=[1], rtol=1e-6), True, [dtype])
        with self.assertRaises(ValueError):
            check_tensor(dict(tensor, rtol=1e-6), False, ["float32"])


class SemanticMetadata(unittest.TestCase):
    def test_coverage_separates_layouts_values_and_attribute_variants(self):
        spec = dict(signature=[{"read": "input_self"}, {"write": "out0"}],
                    functional={"required": ["param_k"], "empty_outputs": ["out0"], "uses_rng": False},
                    attributes=[{"name": "param_k", "type": "int64_t"}], dtypes=["float32"])
        plan = metadata.Rules(spec, "aten::example(Tensor self, int k) -> Tensor")
        plan.shape("out0", "a.out0.ndim() == 1")
        def sample(n, k, value, **extra):
            return dict(attributes={"param_k": k}, input_self=dict(shape=[n], values=[value] * n),
                        out0=dict(shape=[k]), **extra)
        suite = dict(cases=[sample(2, 1, 1), sample(2, 1, 2), sample(2, 0, 1),
                            sample(3, 4, 0, expect_reject="contract")])
        result = relation_coverage(plan, spec, suite)
        self.assertEqual(result["positive_input_layouts"], 1)
        self.assertEqual(result["positive_attributes"], 2)
        self.assertEqual(result["required"], ["param_k"])
        self.assertEqual(result["outputs"]["out0"], dict(shape_relation=True, dtype_relation=False,
                         permits_empty=True, empty_fixture=True, list_lengths=[]))

    def test_index_reduction_guards_and_negatives(self):
        schema = "aten::argmin(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"
        spec = dict(signature=[{"read": "input_self"}, {"write": "out0"}],
                    dtypes=["float32", "int64"], limits="Dense.",
                    attributes=[dict(name="param_dim", type="std::optional<int64_t>"),
                                dict(name="param_keepdim", type="bool")],
                    rule={"symbol": "infini::ops::rules::dense::validate_argmin", "version": 1})
        case = dict(name="dense", attributes={"param_dim": 1, "param_keepdim": False},
                    input_self=dict(dtype="float32", shape=[2, 3], values=list(range(6))),
                    out0=dict(dtype="int64", shape=[2], values=[-1, -1], expected=[0, 0]))
        suite = {"cases": [case]}
        initial = json.dumps(case)
        rendered = metadata.enhance(spec, suite, "#pragma once\n  Footprints f;\n", schema)
        self.assertIn("functional_metadata::reduce", rendered)
        self.assertIn("a.out0.dtype() == DataType::kInt64", rendered)
        self.assertEqual(spec["rule"]["version"], 2)
        self.assertEqual(initial, json.dumps(case))
        negatives = {c["name"]: c for c in suite["cases"][1:]}
        self.assertEqual(negatives["reject_out0_shape"]["out0"]["shape"], [1, 2])
        self.assertEqual(negatives["reject_axis"]["attributes"]["param_dim"], 2)
        self.assertEqual(negatives["reject_out0_dtype"]["out0"]["dtype"], "float32")
        for bad in negatives.values():
            self.assertEqual(bad["expect_reject"], "contract")
            self.assertEqual(bad["out0"]["expected"], [-1, -1])

    def test_broadcast_output_is_not_constrained_to_self(self):
        spec = dict(signature=[{"read": "input_self"}, {"read": "input_mask"},
                               {"read": "input_source"}, {"write": "out0"}],
                    limits="Dense.", attributes=[])
        for op in ("masked_fill", "masked_scatter"):
            checks = metadata.Rules(spec, f"aten::{op}.Tensor(...) -> Tensor").checks
            self.assertIn("broadcast(a.input_self, a.input_mask, a.out0)", checks[0])

    def test_dynamic_metadata_is_not_inferred_from_an_example(self):
        spec = dict(signature=[{"read": "input_self"}, {"write": "out0"}],
                    attributes=[], limits="Dense.", dtypes=["float32"])
        plan = metadata.Rules(spec, "aten::example(Tensor self) -> Tensor")
        self.assertEqual(plan.checks, [])
        suite = dict(cases=[dict(name="dense", attributes={},
                                 out0=dict(dtype="float32", shape=[1], values=[0], expected=[4]))])
        plan.negatives(spec, suite)
        self.assertNotEqual(suite["cases"][-1]["out0"]["dtype"], "float32")
        self.assertEqual(suite["rejected_dtypes"], [suite["cases"][-1]["out0"]["dtype"]])

    def test_capture_sources_deduplicate_without_overwriting(self):
        raw = "aten::example(Tensor self, SymInt k) -> Tensor"
        concrete = raw.replace("SymInt", "int")
        with tempfile.TemporaryDirectory() as t:
            a, b = (Path(t) / name for name in ("a", "b"))
            a.write_text(json.dumps({raw: [[1, 2], [3, None]]}))
            b.write_text(json.dumps({concrete: [[1, 2], [3, 5], [4, 6]]}))
            merged, sources = merge([a, b])
            self.assertEqual((merged, sources), merge([b, a, b]))
            self.assertEqual(merged, {concrete: [[1, 2], [3, 5], [4, 6]]})
            self.assertEqual(sorted(map(len, sources.values())), [1, 2, 2])
            b.write_text(json.dumps({raw: [[1, 3]]}))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                merge([a, b])

    def test_interface_separates_abi_and_sdk_capabilities(self):
        spec = dict(semantics="ATen aten::example(Tensor self, SymInt k) -> Tensor",
                    dtypes=["float32"], rule=dict(header="base/x.h", symbol="validate", version=2))
        changed = dict(spec, dtypes=["float16"], rule=dict(spec["rule"], header="supp/x.h"),
                       semantics=spec["semantics"].replace("SymInt", "int"))
        self.assertEqual(interface_fingerprint(spec), interface_fingerprint(changed))
        for revision in (dict(changed, rule=dict(spec["rule"], version=3)),
                         dict(changed, semantics=spec["semantics"].replace("k)", "dim)"))):
            self.assertNotEqual(interface_fingerprint(spec), interface_fingerprint(revision))


class GeneratedPackageAudit(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "generated"
        generate(self.root, {"device": "cpu", "torch": "fixture"})
        self.manifest = self.root / "manifest.json"
        self.contract = next((self.root / "contracts").rglob("*.json"))
        self.suite = next((self.root / "suites").rglob("*.json"))

    def test_compare_catches_drift(self):
        base = audit([self.root])
        current = audit([self.root])
        row, = current["packages"][0]["checks"]
        key = row["contract"]
        row["dtypes"] = ["bfloat16"]
        report = compare(current, base)
        self.assertEqual(report["interface_drift"], [])
        self.assertEqual(report["dtype_changes"][0]["contract"], key)
        row["interface_sha256"] = "0" * 64
        self.assertEqual(compare(current, base)["interface_drift"], [key])
        row["contract"] = "nonoverlapping"
        with self.assertRaisesRegex(ValueError, "no contract"):
            compare(current, base)

    def test_package_is_read_only(self):
        before = checksum(self.root)
        result = audit([self.root])
        self.assertEqual(before, checksum(self.root))
        self.assertEqual(result["contracts"], 1)
        self.assertEqual(result["with_findings"], 0)
        row, = result["packages"][0]["checks"]
        self.assertEqual(row["slots"]["order"], {"access": "read", "types": ["int32"]})
        self.assertEqual(row["slots"]["out"]["access"], "write")
        self.assertEqual(row["unobserved_storage"], [])

    def test_duplicate_case_name_changes_do_not_count_as_distinct_inputs(self):
        doc = json.loads(self.suite.read_text())
        positive = next(case for case in doc["cases"] if "expect_reject" not in case)
        reject = next(case for case in doc["cases"] if case.get("expect_reject") == "contract")
        doc["cases"] = [positive, dict(positive, name="renamed")]
        self.suite.write_text(json.dumps(doc))
        result = audit([self.root])
        self.assertEqual(result["with_findings"], 1)
        notes = result["packages"][0]["checks"][0]["findings"]
        self.assertTrue(any("mandatory contract rejection" in note for note in notes))
        doc["cases"].append(reject)
        self.suite.write_text(json.dumps(doc))
        report = self.root.parent / "audit.json"
        self.assertEqual(main([str(self.root), "--output", str(report)]), 1)
        row, = json.loads(report.read_text())["packages"][0]["checks"]
        self.assertTrue(any("distinct authored" in note for note in row["findings"]))

    def test_unused_integer_storage_is_not_an_execution_failure(self):
        spec = json.loads(self.contract.read_text())
        spec["dtypes"].append("int64")
        self.contract.write_text(json.dumps(spec))
        result = audit([self.root])
        self.assertEqual(result["with_findings"], 1)
        row, = result["packages"][0]["checks"]
        self.assertEqual(row["unobserved_storage"], ["int64"])
        self.assertEqual(row["slots"]["order"]["types"], ["int32"])

    def test_excluded_storage_requires_a_mandatory_negative(self):
        doc = json.loads(self.suite.read_text())
        for types in ([], ["float32"], ["unknown"], ["int64", "int64"]):
            self.suite.write_text(json.dumps(dict(doc, rejected_dtypes=types)))
            with self.assertRaisesRegex(ValueError, "invalid rejected dtype domain"):
                audit([self.root])
        doc["rejected_dtypes"] = ["int64"]
        self.suite.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "missing mandatory dtype rejection"):
            audit([self.root])
        positive = next(c for c in doc["cases"] if "expect_reject" not in c)
        probe = dict(positive, name="bad_index_storage", order=dict(positive["order"], dtype="int64"))
        doc["cases"].append(probe)
        self.suite.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "unsupported shared tensor-case dtype"):
            audit([self.root])
        probe["expect_reject"] = "contract"
        probe["out"] = dict(probe["out"], expected=probe["out"]["values"])
        self.suite.write_text(json.dumps(doc))
        self.assertEqual(audit([self.root])["with_findings"], 0)
        from generate_suites import generate as export
        for arg in ("suite_output_dir", "tensor_output_dir"):
            dest = self.root.parent / arg
            dest.mkdir()
            export([self.contract], [self.suite], None, **{arg: dest})
            exported = dest / self.suite.name
            self.assertEqual(json.loads(exported.read_text())["rejected_dtypes"], ["int64"])
            export([self.contract], [exported], None)

    def test_reject_incomplete_package(self):
        self.suite.rename(self.suite.with_suffix(".bak"))
        with self.assertRaisesRegex(ValueError, "same-path"):
            audit([self.root])

    def test_reject_obsolete_registration(self):
        (self.root / "providers" / "old.cc").write_text("INFINIOPS_REGISTER_OPERATOR(Old)\n")
        with self.assertRaisesRegex(ValueError, "obsolete provider"):
            audit([self.root])

    def test_reject_duplicate_builtin(self):
        source = Path(__file__).resolve().parents[1]
        path = next((source / "contracts").rglob("*.json")).relative_to(source / "contracts")
        for group in ("contracts", "suites"):
            target = self.root / group / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / group / path).read_bytes())
        manifest = json.loads(self.manifest.read_text())
        manifest["generated"] = [self.contract.stem, path.stem]
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "duplicate catalog identity"):
            audit([self.root])

    def test_reject_stale_manifest(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["generated"] = ["orphan"]
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            audit([self.root])

    def test_reject_mixed_sdks_and_duplicate_anchors(self):
        other = self.root.parent / "other"
        generate(other, {"device": "cpu", "torch": "fixture2"})
        with self.assertRaisesRegex(ValueError, "conflicting torch"):
            audit([self.root, other])
        with self.assertRaisesRegex(ValueError, "duplicate registration"):
            audit([self.root, self.root])

    def test_unavailable_package_does_not_create_coverage(self):
        empty = self.root.parent / "empty"
        empty.mkdir()
        (empty / "manifest.json").write_text(json.dumps({
            "device": "cpu", "torch": "fixture", "generated": {}, "unavailable": {"op": "absent"}
        }))
        result = audit([empty])
        self.assertEqual(result["contracts"], 0)
        self.assertEqual(result["packages"][0]["checks"], [])

    def test_leaf_registrations_keep_their_own_source_identities(self):
        for suffix in ("one", "two"):
            (self.root / "providers" / (suffix + ".cc")).write_text(
                f"INFINIOPS_IMPLEMENTATION(VARIANT, {suffix})\n")
        result = audit([self.root])
        self.assertEqual(len(result["packages"][0]["anchors"]), 3)

    def test_rule_header_must_be_available(self):
        doc = json.loads(self.contract.read_text())
        (self.root / "include" / doc["rule"]["header"]).unlink()
        with self.assertRaisesRegex(ValueError, "missing rule header"):
            audit([self.root])


if __name__ == "__main__":
    unittest.main()
