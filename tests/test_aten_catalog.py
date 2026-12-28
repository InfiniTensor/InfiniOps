"""Check ATen schema selection without a PyTorch import or a particular wheel."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import aten_catalog


class Catalog(unittest.TestCase):
    def test_semantics_not_overload_count(self):
        examples = [
            "aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor",
            "aten::add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor",
            "aten::add.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)",
            "aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)",
            "aten::add.int(int a, int b) -> int",
            "aten::absolute(Tensor self) -> Tensor",
            "aten::special_expit(Tensor self) -> Tensor",
            "aten::pow.Tensor_Scalar(Tensor self, Scalar exponent) -> Tensor",
            "aten::pow.Scalar(Scalar self, Tensor exponent) -> Tensor",
        ]
        expected = {"add_scalar": examples[1], "pow_scalar": examples[7], "pow_scalar_left": examples[8]}
        for source in (examples, reversed(examples), examples * 2):
            self.assertEqual(aten_catalog.select(source, {"add"}), expected)

    def test_equivalent_public_contracts(self):
        for key, existing in [
            ("div.Tensor", "div_tensor"),
            ("isinf", "is_inf"),
            ("mse_loss", "mse"),
            ("_softmax_backward_data", "softmax_backward"),
            ("_foreach_sqrt", "foreach_sqrt"),
            ("_fused_rms_norm", "rms_norm_with_stats"),
            ("addcmul", "addcmul_scalar"),
            ("constant_pad_nd", "pad_constant"),
        ]:
            source = [f"aten::{key}(Tensor x) -> Tensor"]
            with self.subTest(key=key):
                self.assertTrue(aten_catalog.select(source, set()))
                self.assertFalse(aten_catalog.select(source, {existing}))

    def test_axis_insertion_does_not_hide_element_gather(self):
        schema = "aten::gather(Tensor self, int dim, Tensor index, *, bool sparse_grad=False) -> Tensor"
        self.assertEqual(aten_catalog.select([schema], {"gather_axis", "take_along_dim"}),
                         {"gather": schema})
        self.assertFalse(aten_catalog.select([schema], {"gather"}))

    def test_list_scalar_and_tensor_variants(self):
        examples = [
            "aten::_foreach_mul.List(Tensor[] self, Tensor[] other) -> Tensor[]",
            "aten::_foreach_mul.Scalar(Tensor[] self, Scalar scalar) -> Tensor[]",
            "aten::_foreach_mul.ScalarList(Tensor[] self, Scalar[] scalars) -> Tensor[]",
            "aten::_foreach_mul.Tensor(Tensor[] self, Tensor other) -> Tensor[]",
        ]
        self.assertEqual(
            aten_catalog.select(examples, {"foreach_mul_scalar"}),
            {
                "foreach_mul_list": examples[0],
                "foreach_mul_scalar_list": examples[2],
                "foreach_mul_tensor": examples[3],
            },
        )

    def test_default_device_dtype_and_named_dimensions_do_not_multiply(self):
        examples = [
            "aten::transpose.Dimname(Tensor(a) self, str dim0, str dim1) -> Tensor(a)",
            "aten::transpose.int(Tensor(a) self, int dim0, int dim1) -> Tensor(a)",
            "aten::baddbmm(Tensor self, Tensor batch1, Tensor batch2) -> Tensor",
            "aten::baddbmm.dtype(Tensor self, Tensor batch1, Tensor batch2, ScalarType out_dtype) -> Tensor",
            "aten::cudnn_convolution(Tensor self, Tensor weight) -> Tensor",
            "aten::miopen_convolution(Tensor self, Tensor weight) -> Tensor",
            "aten::miopen_convolution_relu(Tensor self, Tensor weight) -> Tensor",
            "aten::cudnn_convolution_relu(Tensor self, Tensor weight) -> Tensor",
        ]
        self.assertEqual(
            aten_catalog.select(examples, set()),
            {"transpose": examples[1], "baddbmm": examples[2], "convolution_relu": examples[7]},
        )

    def test_non_ops_and_unsafe_state(self):
        source = [
            "aten::keys.Tensor(Dict(Tensor, t) self) -> Tensor[](*)",
            "aten::numel(Tensor self) -> int",
            "aten::is_floating_point(Tensor self) -> bool",
            "aten::relu_(Tensor(a!) self) -> Tensor(a!)",
            "aten::_unsafe_index.Tensor(Tensor self, Tensor?[] indices) -> Tensor",
            "aten::_test_foo(Tensor self) -> Tensor",
            "aten::new_empty(Tensor self, int[] sizes) -> Tensor",
            "aten::tensor.int(int t) -> Tensor",
            "aten::split_with_sizes(Tensor(a -> *) self, SymInt[] split_sizes, int dim=0) -> Tensor(a)[]",
            "aten::rrelu_with_noise(Tensor self, Tensor noise) -> Tensor",
            "other::square(Tensor self) -> Tensor",
        ]
        self.assertEqual(aten_catalog.select(source, set()), {})

    def test_mutating_only_and_scalar_calculations_marked_for_review(self):
        examples = [
            "aten::fill_diagonal_(Tensor(a!) self, Scalar fill_value, bool wrap=False) -> Tensor(a!)",
            "aten::equal(Tensor self, Tensor other) -> bool",
            "aten::nonzero(Tensor self) -> Tensor",
            "aten::rand(SymInt[] size, *, ScalarType? dtype=None) -> Tensor",
        ]
        self.assertEqual(
            set(aten_catalog.select(examples, set())), {"fill_diagonal", "equal", "nonzero", "rand"}
        )
        for schema, expected in zip(
            examples, ["mutable_storage", "scalar_result", "data_dependent_shape", "rng"]
        ):
            self.assertIn(expected, aten_catalog.review_requirements(schema))

    def test_exact_source_signature_and_cross_version_keys(self):
        old = "aten::square(Tensor self) -> Tensor"
        new = "aten::square(Tensor x) -> Tensor"
        for item in (old, new):
            self.assertEqual(aten_catalog.select([item], set()), {"square": item})

    def test_supplemental_allowlist(self):
        examples = [
            "prims::cbrt(Tensor self) -> Tensor",
            "prims::add(Tensor self, Tensor other) -> Tensor",
            "prims::copy_to(Tensor(a!) a, Tensor b) -> Tensor(a!)",
            "quantized::add(Tensor qa, Tensor qb, float scale, int zero_point) -> Tensor qc",
            "quantized::add.out(Tensor qa, Tensor qb, Tensor(a!) out) -> Tensor(a!)",
            "quantized::linear_dynamic_fp16(Tensor X, Tensor W) -> Tensor",
            "aten::add.Tensor(Tensor self, Tensor other) -> Tensor",
        ]
        self.assertEqual(
            aten_catalog.select_supplemental(examples, {"add"}),
            {"cbrt": examples[0], "quantized_add": examples[3]},
        )
        self.assertEqual(aten_catalog.select_supplemental(examples, {"cbrt", "quantized_add"}), {})


class Attributes(unittest.TestCase):
    """SDK-independent type and source-generation checks."""

    @staticmethod
    def argument(kind, name="option", length=None, default=...):
        from types import SimpleNamespace

        return SimpleNamespace(
            name=name,
            real_type=kind,
            N=length,
            has_default_value=lambda: default is not ...,
            default_value=default,
        )

    def test_strings_are_bytes_not_source(self):
        from generate_contracts import attribute_literal

        for text in ('" #include <untrusted>', "a\x00b", "三维", "\\x7f", ""):
            data = text.encode("utf-8")
            literal = attribute_literal("std::string", text)
            self.assertEqual(
                literal, 'std::string("' + "".join(f"\\{c:03o}" for c in data) + f'", {len(data)})'
            )
        self.assertEqual(attribute_literal("std::optional<std::string>", None), "std::nullopt")

    def test_numeric_and_boolean_lists_are_distinct(self):
        from aten_pack.attributes import encode

        mask = self.argument("List[bool]", length=2)
        attr, stored, cpp, replay = encode(mask, [True, False], True)
        self.assertEqual(
            attr, {"name": "param_option", "type": "std::vector<bool>", "default": [False, False]}
        )
        self.assertEqual(stored, replay)
        self.assertIn("value.size() == 2", cpp)
        self.assertIn("BoolType", cpp)
        for invalid in ([True], [True, 0], [False, False, True], None):
            with self.assertRaises(ValueError):
                encode(mask, invalid, True)
        numbers = self.argument("List[number]")
        attr, stored, cpp, replay = encode(numbers, [0.25, -3], True)
        self.assertEqual(stored, [0.25, -3.0])
        self.assertEqual(replay, stored)
        self.assertEqual(attr["type"], "std::vector<double>")
        self.assertIn("NumberType", cpp)
        self.assertNotIn("0.25", cpp)
        for invalid in ([None], [False], [float("nan")], [float("inf")], [2**53 + 1]):
            with self.assertRaises(ValueError):
                encode(numbers, invalid, True)

    def test_defaults_and_replay(self):
        from aten_pack.attributes import encode

        arg = self.argument("Optional[str]", default=None)
        attr, stored, cpp, replay = encode(arg, None, False)
        self.assertIsNone(attr["default"])
        self.assertIsNone(stored)
        self.assertIsNone(replay)
        self.assertIn("v.param_option", cpp)
        self.assertEqual(encode(arg, "trunc", True)[1], "trunc")
        self.assertEqual(encode(arg, "floor", True)[2], cpp)
        with self.assertRaises(ValueError):
            encode(self.argument("str"), None, False)
        with self.assertRaises(ValueError):
            encode(self.argument("str", "field.bad"), "", True)
        with self.assertRaises(ValueError):
            encode(self.argument("Storage"), "x", True)

    def test_tuning_codec_accepts_owned_values(self):
        import generate_contracts
        import generate_tuning_codec

        spec = generate_contracts.read_contract(
            Path(__file__).resolve().parents[1] / "contracts/arithmetic/clamp_scalar.json"
        )
        original = generate_contracts.canonical_contract(spec)
        spec["attributes"] = [
            {"name": "description", "type": "std::string", "default": "a"},
            {"name": "weights", "type": "std::vector<double>", "default": [0.5, 1.0]},
            {"name": "mask", "type": "std::vector<bool>", "default": [True, False]},
            {"name": "present", "type": "std::optional<bool>", "default": None},
        ]
        key = generate_tuning_codec.generate(spec)
        for field in spec["attributes"]:
            self.assertIn(f"key.append(attrs.{field['name']});", key)
        self.assertNotEqual(original, generate_contracts.canonical_contract(spec))


if __name__ == "__main__":
    unittest.main()
