"""Host-side generation checks. These tests need neither Torch nor an accelerator."""
import copy
import json
import tempfile
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

from aten_pack.metadata import Rules, enhance, regenerate


def contract(reads, writes=1, attrs=(), dtypes=("float32", "int64")):
    return dict(signature=[{"read": "input_" + name} for name in reads]
                + [{"write": f"out{i}"} for i in range(writes)],
                attributes=[dict(name="param_" + name, type=kind, default=0) for name, kind in attrs],
                dtypes=list(dtypes), limits="Dense.",
                rule={"symbol": "infini::ops::rules::dense::validate_example", "version": 1})


def tensor(kind, shape, values, write=False):
    obj = dict(dtype=kind, shape=shape, values=values)
    if write:
        obj["expected"] = list(values)
    return obj


class StaticRelations(unittest.TestCase):
    def test_a_checked_sibling_is_not_output_coverage(self):
        for op, inputs, count in (
            ("adaptive_max_pool2d", ["self"], 2),
            ("fractional_max_pool3d", ["self", "random_samples"], 2),
            ("max_pool1d_with_indices", ["self"], 2),
            ("fake_quantize_per_tensor_affine_cachemask", ["self"], 2),
            ("_fake_quantize_learnable_per_tensor_affine_backward",
             ["grad", "self", "scale", "zero_point"], 3),
            ("linalg_cholesky_ex", ["self"], 2),
            ("linalg_eigh", ["self"], 2),
        ):
            with self.subTest(op=op):
                plan = Rules(contract(inputs, writes=count), f"aten::{op}(...) -> (...)")
                self.assertEqual(set(plan.outputs), plan.shapes)
                self.assertEqual(set(plan.outputs), plan.types)

    def test_multinomial_checks_result_type_and_length_without_readback(self):
        spec = contract(["self"], attrs=[("num_samples", "int64_t"), ("replacement", "bool")])
        schema = ("aten::multinomial(Tensor self, SymInt num_samples, bool replacement=False, "
                  "*, Generator? generator=None) -> Tensor")
        case = dict(name="dense", attributes={"param_num_samples": 1, "param_replacement": True},
                    input_self=tensor("float32", [2, 2], [1, 0, 0, 1]),
                    out0=tensor("int64", [2, 1], [0, 0], True))
        suite = {"cases": [copy.deepcopy(case)]}
        body = enhance(spec, suite, "#pragma once\n  Footprints f;\n  f.write(a.out0);\n", schema)
        self.assertIn("samples(a.input_self, a.out0, v.param_num_samples, v.param_replacement)", body)
        self.assertIn("a.out0.dtype() == DataType::kInt64", body)
        self.assertNotIn("data_ptr", body)
        self.assertNotIn("synchronize", body)
        self.assertEqual(case, suite["cases"][0])
        self.assertIn("param_num_samples", spec["functional"]["required"])
        self.assertNotIn("default", spec["attributes"][0])
        self.assertTrue(spec["functional"]["uses_rng"])
        cases = {c["name"]: c for c in suite["cases"]}
        self.assertEqual(cases["reject_out0_role"]["out0"]["dtype"], "float32")
        self.assertNotIn(cases["reject_out0_dtype"]["out0"]["dtype"], spec["dtypes"])
        self.assertEqual(cases["reject_out0_shape"]["out0"]["shape"], [1, 2, 1])

    def test_dynamic_count_does_not_disable_other_output_checks(self):
        spec = contract(["self"], 3, [("return_inverse", "bool"), ("return_counts", "bool")])
        schema = ("aten::_unique2(Tensor self, bool sorted=True, bool return_inverse=False, "
                  "bool return_counts=False) -> (Tensor, Tensor, Tensor)")
        p = Rules(spec, schema)
        self.assertEqual(p.shapes, {"out0", "out1", "out2"})
        self.assertEqual(p.types, p.shapes)
        self.assertIn("distinct(", p.checks[0])
        self.assertIn("v.param_return_counts", p.checks[0])
        self.assertIn("a.out2.dtype() == DataType::kInt64", p.checks[-1])

    def test_axis_only_rules_are_completed(self):
        spec = contract(["self"], attrs=[("dim", "int64_t"), ("dtype", "std::optional<std::string>")])
        schema = "aten::log_softmax.int(Tensor self, int dim, ScalarType? dtype=None) -> Tensor"
        p = Rules(spec, schema)
        self.assertEqual(p.shapes, {"out0"})
        self.assertEqual(p.types, {"out0"})
        self.assertIn("axis(", p.checks[0])
        self.assertIn("a.out0.shape() == a.input_self.shape()", p.checks[1])
        self.assertIn("v.param_dtype", p.checks[2])

    def test_display_text_cannot_disable_rules(self):
        spec = contract(["self"])
        expected = Rules(spec, "aten::logit(Tensor self, float? eps=None) -> Tensor").checks
        self.assertTrue(expected)
        spec["limits"] = "real/imaginary pairs"
        self.assertEqual(expected, Rules(spec, "aten::logit(Tensor self, float? eps=None) -> Tensor").checks)

    def test_spectral_axes_use_structured_pairs(self):
        spec = contract(["self"], attrs=[("dim", "std::vector<int64_t>")])
        schema = "aten::_fft_c2c(Tensor self, SymInt[] dim, int normalization, bool forward) -> Tensor"
        spec["functional"] = {"complex_inputs": ["input_self"], "complex_outputs": ["out0"]}
        self.assertIn("true, true, false, false", Rules(spec, schema).checks[0])
        spec["functional"]["complex_inputs"] = []
        self.assertIn("false, true, false, false", Rules(spec, schema).checks[0])

    def test_refresh_preserves_authored_rejections_and_guards(self):
        schema = "aten::logit(Tensor self) -> Tensor"
        spec = contract(["self"])
        authored = dict(name="reject_custom_shape", expect_reject="contract",
                        input_self=tensor("float32", [3], [1, 2, 3]),
                        out0=tensor("float32", [2], [0, 0], True), attributes={})
        dense = dict(name="dense", input_self=tensor("float32", [1], [0]),
                     out0=tensor("float32", [1], [0], True), attributes={})
        suite = {"cases": [dense, copy.deepcopy(authored)]}
        custom = '  if (!(local_policy(a))) return Support::No("preserve");'
        header = enhance(spec, suite, "#pragma once\n" + custom + "\n  Footprints f;\n", schema)
        snapshot = copy.deepcopy(suite)
        self.assertEqual(enhance(spec, suite, header, schema), header)
        self.assertIn(custom, header)
        self.assertIn(authored, suite["cases"])
        self.assertEqual(suite, snapshot)
        conflicting = copy.deepcopy(authored)
        conflicting["name"] = "reject_out0_shape"
        suite["cases"].append(conflicting)
        with self.assertRaisesRegex(ValueError, "conflicting generated rejection"):
            enhance(spec, suite, header, schema)

    def test_guard_only_regeneration_is_a_fresh_trial(self):
        schema = "aten::logit(Tensor self) -> Tensor"
        spec = contract(["self"])
        spec["rule"]["header"] = "aten_pack/logit.h"
        suite = {"cases": [dict(name="dense", input_self=tensor("float32", [1], [0]),
                                 out0=tensor("float32", [1], [0], True), attributes={})]}
        bare = "#pragma once\n  Footprints f;\n"
        guarded = enhance(spec, suite, bare, schema)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "input"
            target = root / "trial"
            for kind, payload in (("suites", suite), ("contracts", spec)):
                path = src / kind / "functional/logit.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(payload))
            header = src / "include/aten_pack/logit.h"
            header.parent.mkdir(parents=True)
            header.write_text(bare)
            manifest = dict(generated={"logit": schema}, trial=False, tested_contents="old", tested_runs=[])
            (src / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(regenerate(src, target), 0)
            self.assertEqual((target / "include/aten_pack/logit.h").read_text(), guarded)
            self.assertEqual(header.read_text(), bare)
            fresh = json.loads((target / "manifest.json").read_text())
            self.assertEqual(fresh, dict(generated={"logit": schema}, trial=True))

    def test_equal_sections_are_distinct_from_tensor_split(self):
        spec = contract(["self"], attrs=[("sections", "int64_t"), ("dim", "int64_t")])
        spec["signature"][-1]["list"] = True
        strict = Rules(spec, "aten::vsplit.int(Tensor self, int sections) -> Tensor[]")
        flexible = Rules(spec, "aten::tensor_split.sections(Tensor self, int sections, int dim=0) -> Tensor[]")
        self.assertIn("ndim() >= 2", strict.checks[0])
        self.assertIn("% v.param_sections", strict.checks[1])
        self.assertNotIn("% v.param_sections", " ".join(flexible.checks))


if __name__ == "__main__":
    unittest.main()
