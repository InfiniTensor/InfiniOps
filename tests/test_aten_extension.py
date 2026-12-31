"""ATen-only composition and safe direct output selection."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.compose import compose


class PackageChecks(unittest.TestCase):
    def test_reject_trial_or_duplicate(self):
        with tempfile.TemporaryDirectory() as root:
            first, second, out = (Path(root) / part for part in ("first", "second", "out"))
            data = dict(device="cpu", torch="1", generated={"test": "x"})
            for directory in (first, second):
                directory.mkdir()
                (directory / "manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "qualified"):
                compose(first, second, out)
            data.update(tested_library="lib", tested_package="source")
            (first / "manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                compose(first, second, out, trial=True)
            (second / "manifest.json").write_text(json.dumps(dict(data, torch="2")))
            with self.assertRaisesRegex(ValueError, "torch"):
                compose(first, second, out)
            self.assertFalse(out.exists())

    def test_composition_rechecks_inputs_and_clears_release_state(self):
        from aten_pack.qualify import certify
        from qualification_fixture import runner_report

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("lhs", "rhs"):
                package = root / name
                data = dict(device="cpu", torch="test", trial=True, vjp=[], unavailable={},
                            generated={name: f"aten::{name}(Tensor self) -> Tensor"})
                suite = dict(contract=f"infini.{name}@1:Tensor.out",
                             cases=[dict(name="dense"), dict(name="overlap", expect_reject="contract")])
                for relative in ("boxed.h", "vjp.h", "include/aten_pack/dense.h", "provider-package.cmake",
                                 f"contracts/functional/{name}.json", f"include/aten_pack/{name}.h",
                                 f"suites/functional/{name}.json", "providers/shard.cc"):
                    path = package / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(suite) if relative.startswith("suites/") else "")
                (package / "manifest.json").write_text(json.dumps(data))
                (package / "out_routes.json").write_text("{}")
                certify(package, runner_report(package, "a"*64))
            merged = root / "combined"
            compose(root / "lhs", root / "rhs", merged)
            manifest = json.loads((merged / "manifest.json").read_text())
            self.assertTrue(manifest["trial"])
            self.assertEqual(set(manifest["generated"]), {"lhs", "rhs"})
            self.assertFalse(any(k.startswith("tested_") for k in manifest))
            (root / "lhs/providers/shard.cc").write_text("changed")
            with self.assertRaisesRegex(ValueError, "unchanged qualified"):
                compose(root / "lhs", root / "rhs", root / "invalid")
            self.assertFalse((root / "invalid").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs the optional torch SDK")
class TorchCases(unittest.TestCase):
    def test_only_aten(self):
        import torch
        from aten_pack.generate import lower
        schema = torch._C.parse_schema("custom::sample(Tensor x) -> Tensor")
        with self.assertRaisesRegex(ValueError, "only ATen"):
            lower("sample", schema, [[[{ "dtype": "float32", "shape": [1], "values": [2.] }], {}], None])

    def test_pointwise_out(self):
        import torch
        from aten_pack.direct import emit, pointwise_out
        from aten_pack.probe import probe
        sdk = probe("cpu")["registrations"]
        for packet in (torch.ops.aten.square, torch.ops.aten.maximum, torch.ops.aten.hypot):
            op = packet.default._schema
            self.assertIsNone(pointwise_out(op, {}))
            self.assertEqual(str(pointwise_out(op, sdk)), str(packet.out._schema))
        for op in (torch.ops.aten.mm.default, torch.ops.aten.transpose.int,
                   torch.ops.aten.max.dim, torch.ops.aten.add.Scalar):
            self.assertIsNone(pointwise_out(op._schema, sdk))
        fn = torch.ops.aten.isinf.default._schema
        cases = [{"input_self": {"dtype": "float32"}, "out0": {"dtype": "bool"}}]
        text, _ = emit(fn, sdk, {"cases": cases})
        self.assertIn("{at::kFloat, at::kBool}", text)
        self.assertNotIn("{at::kFloat, at::kFloat}", text)
        cases[0]["out0"]["dtype"] = "float64"
        self.assertEqual(emit(fn, sdk, {"cases": cases}), ("", None))

    def test_untagged_derivative_output(self):
        import torch
        from aten_pack.direct import pointwise_out, _shape_preserving_gradient
        packet = torch.ops.aten.hardsigmoid_backward
        schema = packet.grad_input._schema
        self.assertIsNone(pointwise_out(packet.default._schema, {}))
        sdk = {str(schema): ["CPU"]}
        self.assertEqual(str(pointwise_out(packet.default._schema, sdk)), str(schema))
        self.assertFalse(_shape_preserving_gradient(torch.ops.aten.mm.default, torch.ops.aten.mm.out))

        class BadOutput:
            _schema = schema

            def __call__(self, grad, value, *, grad_input):
                return grad_input.clone()

        self.assertFalse(_shape_preserving_gradient(packet.default, BadOutput()))
        for shape in ((), (5,), (3, 2), (2, 3, 4)):
            x = torch.linspace(-4, 4, max(1, torch.Size(shape).numel())).reshape(shape)
            grad = torch.ones_like(x)
            out = torch.empty_like(x)
            self.assertIs(packet.grad_input(grad, x, grad_input=out), out)
            torch.testing.assert_close(out, packet.default(grad, x))

    def test_factories_and_index_list(self):
        import torch
        from aten_pack.generate import lower
        from aten_pack.fixtures import _encode

        sample = [[[[2, 4]], {}], None]
        spec, case, _, program, _ = lower("ones", torch.ops.aten.ones.default._schema, sample)
        self.assertIn("view(a.out0).device()", program)
        self.assertEqual(spec["signature"], [{"write": "out0"}])
        self.assertEqual(case["cases"][0]["out0"]["expected"], [1.] * 8)
        arg = torch.arange(6).reshape(2, 3)
        op = torch.ops.aten.index.Tensor._schema
        sample = [[_encode((arg, [torch.tensor([1])])), {}], None]
        spec, case, _, program, _ = lower("index", op, sample)
        self.assertIn("push_indices", program)
        self.assertEqual(case["cases"][0]["out0"]["expected"], [3, 4, 5])
        sample[0][0][1] = [None]
        with self.assertRaisesRegex(ValueError, "indices"):
            lower("index", op, sample)

    def test_concrete_scalar_drift(self):
        from aten_pack.generate import concrete_schema
        actual = concrete_schema("aten::x(Tensor x, SymInt dim, SymInt[] widths) -> SymInt")
        self.assertEqual(actual, "aten::x(Tensor x, int dim, SymInt[] widths) -> SymInt")

    def test_empty_result_requires_opt_in(self):
        import torch
        from aten_pack.generate import lower
        from aten_pack.fixtures import _encode

        sample = [[[_encode(torch.zeros(2))], {}], None]
        schema = torch.ops.aten.nonzero.default._schema
        with self.assertRaisesRegex(ValueError, "empty"):
            lower("nonzero", schema, sample)
        _, suite, header, _, _ = lower("nonzero", schema, sample, accept_empty=True)
        self.assertEqual(suite["cases"][0]["out0"]["shape"], [0, 1])
        self.assertIn("write_optional_empty", header)

    def test_rng_isolation(self):
        import torch
        from aten_pack.generate import lower
        from aten_pack.fixtures import _encode

        sample = [[[_encode(torch.ones(5))], {}], None]
        schema = torch.ops.aten.bernoulli.default._schema
        initial = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "RNG dependency"):
            lower("bernoulli", schema, sample)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        lower("bernoulli", schema, sample, allow_rng=True)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_named_gradient_order_and_shape(self):
        import torch
        from aten_pack.generate import lower
        from aten_pack.gradients import prepare
        from dataclasses import replace

        definitions, catalog, samples = prepare()
        op = definitions["add_grad"]
        schema = torch._C.parse_schema(catalog["add_grad"])
        sample = samples[str(schema)][0]
        spec, suite, _, body, _ = lower("add_grad", schema, sample, backward=True, gradient=op)
        self.assertEqual(spec["signature"], [{"read": "grad_output"}, {"write": "out0"}, {"write": "out1"}])
        case = suite["cases"][0]
        self.assertEqual(case["out1"]["shape"], [1, 3])
        expected = .5 * torch.tensor(case["grad_output"]["values"]).reshape(2, 3).sum(0)
        torch.testing.assert_close(torch.tensor(case["out1"]["expected"]), expected)
        self.assertEqual(body.count("tape.metadata"), 2)
        with self.assertRaisesRegex(ValueError, "order"):
            lower("add_grad", schema, sample, backward=True, gradient=replace(op, wrt=("other", "self")))
        product = definitions["mul_grad"]
        with self.assertRaises(AssertionError):
            replace(product, metadata=("self",)).reference(list(product.args))

    def test_complex_pair_and_wrong_axis(self):
        import torch
        from aten_pack.generate import lower
        from aten_pack.fixtures import _encode

        op = torch.ops.aten.conj_physical.default._schema
        sample = [[[_encode(torch.tensor([[2., 1.]]))], {}], None]
        _, suite, header, body, _ = lower("conjugate", op, sample, complex_inputs=("self",),
                                           complex_outputs=(0,))
        self.assertEqual(suite["cases"][0]["out0"]["expected"], [2., -1.])
        self.assertIn("push_complex", body)
        self.assertIn("check_complex", body)
        self.assertIn("real/imaginary pairs", header)
        with self.assertRaisesRegex(ValueError, "results"):
            lower("wrong", op, sample, complex_outputs=(1,))


if __name__ == "__main__":
    unittest.main()
