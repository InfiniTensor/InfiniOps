"""CPU replay tests for optional ATen precision probes."""
import copy
import json
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from aten_pack import fixtures, precision
    from aten_pack.generate import lower


@unittest.skipIf(torch is None, "PyTorch CPU SDK not installed")
class Precision(unittest.TestCase):
    def fixture(self, fn, *args, backward=False, **kwargs):
        op = fn._schema
        sample = fixtures._encode([[args, kwargs], fn(*args, **kwargs)])
        spec, suite, *_ = lower("example", op, sample, backward=backward)
        saved = copy.deepcopy((sample, suite["cases"]))
        report = precision.augment("example", op, sample, spec, suite, backward=backward, lower=lower)
        self.assertEqual((sample, suite["cases"][:2]), saved)
        return report, spec, {c["name"]: c for c in suite["cases"][2:]}

    def test_partial_qualification_keeps_only_verified_cases(self):
        from aten_pack.generate import generate
        from aten_pack.qualify import checksum

        fn = torch.ops.aten.square.default
        x = torch.tensor([0.25, 0.5, 1.5])
        sample = fixtures._encode([[[x], {}], fn(x)])
        schema = str(fn._schema)
        profile = dict(device="cpu", torch=str(torch.__version__), registrations={schema: ["CPU"]})
        args = dict(captures={schema: [sample]}, dispatch=profile, mode="forward",
                    dtypes=precision.DTYPES, include={"square"})
        with tempfile.TemporaryDirectory() as temp:
            trial, target = (Path(temp) / part for part in ("trial", "target"))
            generate(trial, **args)
            contract = "infini.square@1:Tensor.out/"
            evidence = dict(device="cpu", torch=profile["torch"], library="a"*64, package=checksum(trial),
                            qualified={"square": {"cases": {contract + "dense": [1., 2., 3.],
                                      contract + "alternate": [1., 2., 3.],
                                      contract + "dense_float16": [1., 2., 3.]}}}, failed={},
                            failed_precision={"square": {"bfloat16": "unsupported"}})
            from qualification_fixture import verified_report
            evidence = verified_report(evidence)
            generate(target, **args, evidence=evidence)
            suite = json.loads((target / "suites/functional/square.json").read_text())
            spec = json.loads((target / "contracts/functional/square.json").read_text())
            self.assertEqual([c["name"] for c in suite["cases"]],
                             ["dense", "overlapping_destination", "alternate", "dense_float16",
                              "reject_out0_shape", "reject_out0_dtype"])
            self.assertEqual(spec["dtypes"], ["float16", "float32"])
            self.assertIn("ATen package requires cpu", (trial / "provider-package.cmake").read_text())
            evidence["failed_precision"]["square"]["float16"] = "unsupported"
            del evidence["qualified"]["square"]["cases"][contract + "dense_float16"]
            minimal = Path(temp) / "minimal"
            generate(minimal, **args, evidence=evidence)
            remaining = json.loads((minimal / "suites/functional/square.json").read_text())
            self.assertEqual(remaining["cases"], suite["cases"][:3] + suite["cases"][4:])
            evidence["failed_precision"].clear()
            with self.assertRaisesRegex(ValueError, "inconsistent precision evidence"):
                generate(Path(temp) / "bad", **args, evidence=evidence)

    def test_distinct_capture_inputs_are_retained(self):
        from aten_pack.generate import generate
        from aten_pack.samples import merge

        fn = torch.ops.aten.square.default
        schema = str(fn._schema)
        profile = dict(device="cpu", torch=str(torch.__version__), registrations={schema: ["CPU"]})
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for i, size in enumerate((2, 5)):
                x = torch.arange(size, dtype=torch.float32)
                item = fixtures._encode([[[x], {}], fn(x)])
                path = Path(temp) / str(i)
                path.write_text(json.dumps({schema: [item]}))
                paths.append(path)
            captures, sources = merge(paths)
            trial = Path(temp) / "trial"
            generate(trial, captures, profile, mode="forward", sources=sources, include={"square"})
            suite = json.loads((trial / "suites/functional/square.json").read_text())
            report = json.loads((trial / "captures.json").read_text())
            names = set(report["replay"]["square"].values())
            shapes = [c["input_self"]["shape"] for c in suite["cases"] if c["name"] in names]
            self.assertEqual(sorted(shapes), [[2], [5]])

    def test_stale_generated_rule_and_missing_probe_are_findings(self):
        from aten_pack.generate import generate
        from check_generated_packages import audit

        fn = torch.ops.aten.argmin.default
        schema = str(fn._schema)
        profile = dict(device="cpu", torch=str(torch.__version__), registrations={schema: ["CPU"]})
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        item = fixtures._encode([[[x, 1], {}], fn(x, 1)])
        with tempfile.TemporaryDirectory() as temp:
            trial = Path(temp) / "trial"
            generate(trial, {schema: [item]}, profile, mode="forward", include={"argmin"})
            self.assertEqual(audit([trial])["with_findings"], 0)
            header = trial / "include/aten_pack/argmin.h"
            header.write_text(header.read_text().replace("DataType::kInt64", "DataType::kFloat32"))
            path = trial / "suites/functional/argmin.json"
            suite = json.loads(path.read_text())
            suite["cases"] = [c for c in suite["cases"] if c["name"] != "reject_axis"]
            path.write_text(json.dumps(suite))
            findings = audit([trial])["packages"][0]["checks"][0]["findings"]
            self.assertIn("stale functional metadata checks: argmin", findings)
            self.assertIn("missing semantic rejection: argmin/reject_axis", findings)

    def test_reference_recomputed_after_rounding(self):
        status, spec, cases = self.fixture(torch.ops.aten.sub.Tensor,
                                           torch.tensor([1.0001]), torch.tensor([1.0]))
        self.assertEqual(set(status.values()), {"added"})
        self.assertEqual(spec["dtypes"], ["bfloat16", "float16", "float32"])
        for case in cases.values():
            # Casting an FP32 difference to FP16/BF16 would leave it nonzero.
            self.assertEqual(case["out0"]["expected"], [0])
            self.assertEqual(case["out0"]["atol"], 0)

    def test_indices_and_scalar_parameters(self):
        _, _, cases = self.fixture(torch.ops.aten.index_select.default, torch.arange(4.), 0,
                                   index=torch.tensor([3, 2]))
        self.assertEqual(len(cases), 2)
        for case in cases.values():
            self.assertEqual(case["input_index"]["dtype"], "int64")
            self.assertEqual(case["input_index"]["values"], [3, 2])
            self.assertEqual(case["attributes"]["param_dim"], 0)
            self.assertEqual(case["out0"]["expected"], [3, 2])
        _, _, cases = self.fixture(torch.ops.aten.topk.default, torch.arange(4.), 2)
        self.assertEqual(len(cases), 2)
        for case in cases.values():
            self.assertEqual(case["out1"]["dtype"], "int64")
            self.assertEqual(case["out1"]["atol"], 0)
            self.assertEqual(case["out1"]["expected"], [3, 2])

    def test_dtype_argument_and_tensor_list(self):
        _, _, cases = self.fixture(torch.ops.aten.sum.default, torch.arange(4.), dtype=torch.float32)
        self.assertEqual(len(cases), 2)
        for case in cases.values():
            self.assertEqual(case["attributes"]["param_dtype"], "float32")
            self.assertEqual(case["out0"]["dtype"], "float32")
            self.assertEqual(case["out0"]["shape"], [])
        _, _, cases = self.fixture(torch.ops.aten.cat.default, [torch.ones(1), torch.ones(2)])
        for dtype in precision.DTYPES:
            args = cases["dense_" + dtype]["input_tensors"]
            self.assertEqual([t["dtype"] for t in args], [dtype, dtype])

    def test_quantization_metadata_is_preserved(self):
        fn = torch.ops.aten.fake_quantize_per_channel_affine.default
        args = [torch.ones(2), torch.tensor([.1, .2]), torch.zeros(2, dtype=torch.int32), 0, -128, 127]
        sample = fixtures._encode([[args, {}], None])
        for dtype in precision.DTYPES:
            converted, _ = precision.inputs(fn._schema, sample, dtype)
            self.assertEqual(converted[0]["dtype"], dtype)
            self.assertEqual(converted[1:], sample[0][0][1:])

    def test_integral_only_and_mutation(self):
        status, spec, cases = self.fixture(torch.ops.aten.neg.default, torch.tensor([2]))
        self.assertEqual(set(status.values()), {"no floating data input"})
        self.assertEqual(spec["dtypes"], ["int64"])
        self.assertFalse(cases)
        with self.assertRaisesRegex(ValueError, "mutable"):
            precision.inputs(torch.ops.aten.neg_.default._schema, [[[], {}], None], "float16")

    def test_independent_range_and_result_checks(self):
        for value, reason in [(70000., "input overflow"), (1e-10, "input underflow")]:
            status, spec, cases = self.fixture(torch.ops.aten.neg.default, torch.tensor([value]))
            self.assertEqual(status, {"float16": reason, "bfloat16": "added"})
            self.assertEqual(spec["dtypes"], ["bfloat16", "float32"])
            self.assertEqual(set(cases), {"dense_bfloat16"})
        status, _, _ = self.fixture(torch.ops.aten.square.default, torch.tensor([512.]))
        self.assertNotEqual(status["float16"], "added")
        self.assertEqual(status["bfloat16"], "added")

    def test_failed_probe_isolated_and_rng_restored(self):
        fn = torch.ops.aten.neg.default
        args = [torch.ones(3)]
        sample = fixtures._encode([[args, {}], fn(*args)])
        spec, suite, *_ = lower("example", fn._schema, sample)
        state = torch.get_rng_state()

        def probe(name, op, item, **kw):
            if item[0][0][0]["dtype"] == "float16":
                torch.rand(1)
                raise RuntimeError("unsupported precision")
            return lower(name, op, item, **kw)

        report = precision.augment("example", fn._schema, sample, spec, suite, lower=probe)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(report, {"float16": "unsupported precision", "bfloat16": "added"})
        self.assertEqual(spec["dtypes"], ["bfloat16", "float32"])
        again = precision.augment("example", fn._schema, sample, spec, suite,
                                  lower=lower, dtypes=("bfloat16",))
        self.assertEqual(again, {"bfloat16": "already present"})
        self.assertEqual(len(suite["cases"]), 3)

    def test_vjp_declares_only_visible_storage(self):
        # Forward topk returns both values and indices. Only its floating
        # cotangent appears in the VJP. An actual input index stays public.
        x = torch.tensor([4., 2., 6.])
        _, spec, _ = self.fixture(torch.ops.aten.topk.default, x, 2, backward=True)
        self.assertEqual(spec["dtypes"], ["bfloat16", "float16", "float32"])
        _, spec, _ = self.fixture(torch.ops.aten.index_select.default, x, 0,
                                  torch.tensor([1, 0]), backward=True)
        self.assertEqual(spec["dtypes"], ["bfloat16", "float16", "float32", "int64"])

    def test_vjp_uses_target_precision(self):
        _, _, cases = self.fixture(torch.ops.aten.mul.Tensor, torch.tensor([.125]),
                                   torch.tensor([.25]), backward=True)
        for dtype in precision.DTYPES:
            case = cases["dense_" + dtype]
            self.assertEqual(case["cotangents"][0]["dtype"], dtype)
            self.assertEqual([t["dtype"] for t in case["out0"]], [dtype, dtype])
            self.assertEqual([t["expected"] for t in case["out0"]], [[.0625], [.03125]])
            for t in case["out0"]:
                self.assertLess(t["atol"], torch.finfo(getattr(torch, dtype)).eps)


if __name__ == "__main__":
    unittest.main()
