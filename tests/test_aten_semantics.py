"""Tests for ATen attribute and result roles shared by capture and requalification."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from aten_pack.semantics import auxiliary_checks, refresh_auxiliaries, upgrade
from generate_contracts import emit, read_contract
from generate_suites import _attribute_value


def specimen():
    return dict(id="infini.multinomial", version=1, overload="Tensor.out",
                semantics="Sample indices.", limits="Dense.",
                signature=[{"read": "input_self"}, {"write": "out0"}],
                rule=dict(header="pack/multinomial.h", version=2,
                          symbol="infini::ops::rules::dense::validate_multinomial"),
                dtypes=["float32", "int64"],
                attributes=[dict(name="param_num_samples", type="int64_t", default=0),
                            dict(name="param_replacement", type="bool", default=False)])


MULTINOMIAL = ("aten::multinomial(Tensor self, SymInt num_samples, bool replacement=False, "
               "*, Generator? generator=None) -> Tensor")


class Roles(unittest.TestCase):
    def test_required_versus_optional(self):
        spec = specimen()
        upgrade(spec, MULTINOMIAL, "")
        required, optional = spec["attributes"]
        self.assertTrue(spec["functional"]["uses_rng"])
        self.assertNotIn("default", required)
        self.assertFalse(_attribute_value({}, optional))
        with self.assertRaisesRegex(ValueError, "missing required"):
            _attribute_value({}, required)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multinomial.json"
            path.write_text(json.dumps(spec))
            header = path.with_suffix(".h")
            emit(read_contract(path), path.name, header.parent)
            self.assertIn("Attrs(int64_t arg0, bool arg1 = false)", header.read_text())
            for key, value in (("complex_outputs", ["input_self"]), ("empty_outputs", ["out0"] * 2),
                               ("required", ["missing"]), ("uses_rng", 1)):
                invalid = dict(spec, functional={**spec["functional"], key: value})
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    read_contract(path)

    def test_role_not_inferred_from_storage(self):
        spec = specimen()
        spec["attributes"] = [dict(name="param_dtype", type="DataType", default="float32")]
        upgrade(spec, "aten::view.dtype(Tensor self, ScalarType dtype) -> Tensor", "")
        self.assertEqual(spec["functional"]["required"], ["param_dtype"])
        self.assertNotIn("default", spec["attributes"][0])

    def test_invalid_rng_preserves_sentinel(self):
        spec = specimen()
        suite = {"cases": [dict(name="sample", attributes={"param_num_samples": 2},
                                out0=dict(values=[8, 8], expected=[1, 0]))]}
        for _ in range(2):
            upgrade(spec, MULTINOMIAL, "", suite)
        good, bad = suite["cases"]
        self.assertEqual(good["attributes"]["param_num_samples"], 2)
        self.assertEqual(bad["attributes"]["param_num_samples"], 0)
        self.assertEqual(bad["expect_reject"], "contract")
        self.assertEqual(bad["out0"]["expected"], [8, 8])

    def test_disabled_auxiliaries(self):
        spec = specimen()
        spec["signature"].extend([{"write": "out1"}, {"write": "out2"}])
        suite = {"cases": [dict(name="base", attributes={}, out1={}, out2={})]}
        header = "f.write(a.out0); f.write(a.out1); f.write(a.out2);"
        schema = "aten::unique_consecutive(Tensor self) -> (Tensor, Tensor, Tensor)"
        for _ in range(2):
            header = upgrade(spec, schema, header, suite)
        self.assertEqual(spec["functional"]["empty_outputs"], ["out1", "out2"])
        self.assertEqual(suite["cases"][1]["out2"]["shape"], [0])
        self.assertEqual(len(suite["cases"]), 2)
        checks = auxiliary_checks("aten::unique_consecutive")
        self.assertEqual(len(checks), 2)
        self.assertFalse(auxiliary_checks("aten::sort"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "providers" / "shard.cc"
            path.parent.mkdir()
            path.write_text("struct ImplUnique : Kernel<contracts::Unique> {\n"
                            + " ".join(checks) + "\n};\n")
            for _ in range(2):
                refresh_auxiliaries(root, "unique", schema)
            self.assertEqual(path.read_text().count("v.param_return_counts"), 1)

    def test_stft_real_representation(self):
        spec = specimen()
        spec["attributes"] = [dict(name="param_return_complex", default=None)]
        upgrade(spec, "aten::stft.center(Tensor self, bool? return_complex=None) -> Tensor", "")
        self.assertIs(spec["attributes"][0]["default"], False)


if __name__ == "__main__":
    unittest.main()
