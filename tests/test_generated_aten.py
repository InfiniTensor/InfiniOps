"""Exercise ATen provider generation against small, deliberately different SDKs."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
SCRIPT = ROOT / "providers/common/aten/operators/provider_adapter.py"
SPEC = importlib.util.spec_from_file_location("aten_adapter", SCRIPT)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class Fixture:
    def __init__(self, root):
        self.root = self.sdk = root
        self.device = "cpu"
        self.contracts = ROOT / "contracts"
        self.headers = root / "include/ATen/ops"
        self.headers.mkdir(parents=True)
        self.limits = root / "limits.json"
        self.limits.write_text("[]", encoding="utf-8")
        self.version = root / "include/torch/csrc/api/include/torch/version.h"
        self.version.parent.mkdir(parents=True)
        self.version.write_text(
            "#define TORCH_VERSION_MAJOR 2\n#define TORCH_VERSION_MINOR 6\n"
            "#define TORCH_VERSION_PATCH 1\n", encoding="utf-8")
        self.enabled = {"activation/tanh"}
        self.selected = self.enabled.__contains__
        self.watched = set()
        self.watch = self.watched.add
        self.metadata = {}

    def emit(self, path, text, contracts):
        self.units[path] = (text, contracts)

    def skip(self, contract, reason):
        self.missing[contract] = reason

    def run(self):
        self.missing = {}
        self.units = {}
        adapter.generate(self)
        return "".join(text for text, _ in self.units.values())


class GeneratedATen(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.ctx = Fixture(Path(workspace.name))

    def _typed_sdk(self):
        headers = {}
        for entry in adapter._TYPED.values():
            for schema in entry["schema"].split(" | "):
                op = schema.split("(")[0]
                stem = op.split(".")[0].rstrip("_")
                declaration = (f"struct TORCH_API {op.replace('.', '_')} {{\n"
                               f'  static constexpr const char* schema_str = "{schema}";\n}};\n')
                headers.setdefault(stem, set()).add(declaration)
        for name, code in headers.items():
            (self.ctx.headers / f"{name}_ops.h").write_text("".join(sorted(code)), encoding="utf-8")

    def test_cuda_init_only_on_nonempty_nvidia_addmm_dispatch(self):
        self._typed_sdk()
        ctx = self.ctx
        ctx.enabled.clear()
        ctx.enabled.add("linear_algebra/addmm")
        for ctx.device in sorted(adapter._DEVICES):
            text = ctx.run()
            self.assertIn("AtenCallScope", text)
            if ctx.device != "nvidia":
                self.assertNotIn("cuda_init.h", text)
                self.assertNotIn("initialize_cuda_dispatch", text)
                continue
            self.assertIn('#include "cuda_init.h"', text)
            self.assertEqual(text.count("initialize_cuda_dispatch();"), 1)
            order = [text.index(x) for x in ("static void run(", "if (!args.out.numel()) return;",
                     "initialize_cuda_dispatch();", "view(args.out)", "AtenCallScope", "addmm_out::call")]
            self.assertEqual(order, sorted(order))
        ctx.device = "nvidia"
        ctx.enabled.clear()
        ctx.enabled.add("arithmetic/add")
        text = ctx.run()
        self.assertIn("add_out::call", text)
        self.assertNotIn("cuda_init.h", text)
        self.assertNotIn("initialize_cuda_dispatch", text)

    def test_typed_schema_drift_and_partial_domains(self):
        ctx = self.ctx
        ctx.enabled.clear()
        ctx.enabled.update(("arithmetic/add", "arithmetic/where_tensor", "movement/tril",
                            "reduction/max_dim", "linear_algebra/addmm", "activation/gelu"))
        self.assertFalse(ctx.run())
        self.assertEqual(set(ctx.missing), ctx.enabled)
        self._typed_sdk()
        tri = ctx.headers / "tril_ops.h"
        tri.write_text(tri.read_text().replace("int diagonal", "SymInt diagonal"))
        text = ctx.run()
        self.assertFalse(ctx.missing)
        self.assertIn("where_self_out::call(view(args.mask), view(args.input), view(args.other), out)", text)
        self.assertIn("static_cast<int64_t>(attrs.alpha)", text)
        self.assertIn('attrs.tanh_approximation ? "tanh" : "none"', text)
        self.assertIn("attrs.full_fp32", text)
        self.assertIn("attrs.beta, attrs.alpha, out", text)
        self.assertIn("attrs.dim, attrs.keepdim, values, indices", text)
        self.assertIn("indices.data_ptr() != args.indices.data()", text)
        self.assertIn("DataType::kUInt32", text)
        self.assertIn(adapter._TYPED_FILE, ctx.watched)
        add = ctx.headers / "add_ops.h"
        add.write_text(add.read_text().replace("Scalar alpha", "Tensor alpha"))
        self.assertNotIn("add_out::call(", ctx.run())
        self.assertEqual(set(ctx.missing), {"arithmetic/add"})
        self.assertIn("schema", ctx.missing["arithmetic/add"])

    def test_private_typed_uses_exact_overload(self):
        ctx = self._vendor_sdk("ascend", 11)
        self._typed_sdk()
        ctx.enabled.clear()
        ctx.enabled.update(("arithmetic/compare_int64_scalar", "activation/gelu_backward",
                            "activation/gelu", "arithmetic/mul_scalar"))
        text = ctx.run()
        self.assertIn('has_device_out("aten::ge", false, "Scalar_out")', text)
        self.assertIn('has_device_out("aten::lt", false, "Scalar_out")', text)
        self.assertIn("if (attrs.less_than)", text)
        self.assertIn("DataType::kFloat64", text)
        self.assertIn("PrivateUse1", ctx.missing["activation/gelu_backward"])
        self.assertIn("composite", ctx.missing["arithmetic/mul_scalar"])
        self.assertNotIn("gelu_backward_grad_input::call(", text)
        self.assertIn("!attrs.tanh_approximation", text)

    def _capability_report(self, request, decide):
        import probe_aten_types as probe

        results = []
        for item in request["items"]:
            checks = []
            for trial in probe.trials(item):
                check = probe._observation(*trial)
                ok = decide(item, check)
                checks.append(dict(check, code="pass" if ok else "sdk_error",
                                   reason="" if ok else "unavailable"))
            results.append(dict(id=probe.digest(item), checks=checks,
                                reason=next((c["reason"] for c in checks if c["reason"]), "")))
        release = self.ctx.sdk / "version.py"
        release.write_text('__version__ = "2.11.0+test"\n')
        lib = self.ctx.sdk / "libtorch_cpu.so"
        lib.write_bytes(b"test library")
        identity = dict(architecture="test-chip", build="f"*64, sdk=str(self.ctx.sdk.resolve()),
                        files={str(p.resolve()): probe._sha256(p) for p in (release, lib)})
        report = dict(device=request["device"], torch="2.11.0+test", plan=probe.digest(request),
                      results=results, identity=identity)
        report["receipt"] = probe._stamp(report)
        return report

    def test_optional_dtype_profiles_are_atomic_and_scoped(self):
        import probe_aten_types as probe

        ctx = self._vendor_sdk("ascend", 11)
        ctx.enabled = {"movement/copy", "conversion/cast", "creation/fill"}
        ctx.selected = ctx.enabled.__contains__
        self._typed_sdk()
        self.assertNotIn("typed_exceptions", ctx.metadata)
        ctx.run()
        request = probe.plan(ROOT, ctx.device)
        # Empty failure blocks only the no-write domain. A single failed
        # nonempty variant invalidates its entire layout class.
        def eligible(item, check):
            if item["types"][-1] == "uint16":
                return check["name"] != "padded_batch"
            return item["types"][-1] == "float64" and check["domain"] != "empty"
        report = self._capability_report(request, eligible)
        path = ctx.root / "probe.json"
        path.write_text(json.dumps(report))
        adapter.load_capabilities(ctx, path)
        code = ctx.run()
        self.assertIn(ctx.sdk / "version.py", ctx.watched)
        self.assertIn((ctx.sdk / "libtorch_cpu.so").resolve(), ctx.watched)
        self.assertIn("args.out.numel() != 0 && (args.input.IsContiguous() && args.out.IsContiguous())", code)
        self.assertCountEqual(ctx.metadata["typed_exceptions"]["conversion/cast"],
                              [("float32", "float64"), ("float32", "uint16")])
        self.assertEqual(ctx.metadata["tested_domains"]["conversion/cast"],
                         {"float32|float64": ["dense", "strided"], "float32|uint16": ["dense"]})
        self.assertNotIn("!(args.out.dtype() == DataType::kUInt32 &&", code)
        ctx.limits.write_text(json.dumps([dict(device="ascend", contract="conversion/cast",
                                              exclude=["uint16"], reason="narrowed")]))
        self.assertNotIn("!(args.input.dtype() == DataType::kFloat32 && args.out.dtype() == DataType::kUInt16",
                         ctx.run())
        # Verify the receipt and the files independently. A new library with
        # the same version string is not the probed SDK.
        ctx.sdk.joinpath("libtorch_cpu.so").write_bytes(b"rebuilt")
        with self.assertRaisesRegex(ValueError, "changed ATen capability dependency"):
            adapter.load_capabilities(ctx, path)
        results = report["results"]
        with self.assertRaisesRegex(ValueError, "receipt"):
            probe.accepted(request, dict(report, identity=dict(report["identity"], architecture="other")),
                           report["torch"])
        for change in (dict(device="metax"), dict(torch="2.11.0+other"), dict(plan="0"*64),
                       dict(results=results[:-1]), dict(results=results[::-1]),
                       dict(results=[dict(results[0], checks=results[0]["checks"][:-1]), *results[1:]])):
            changed = dict(report, **change)
            changed["receipt"] = probe._stamp(changed)
            with self.assertRaises(ValueError):
                probe.accepted(request, changed, report["torch"])

    def test_empty_samples_cannot_qualify_nonempty_storage(self):
        import probe_aten_types as probe

        request = probe.plan(ROOT, "ascend")
        report = self._capability_report(request, lambda item, check: check["domain"] == "empty")
        self.assertFalse(probe.accepted(request, report, report["torch"]))
        report = self._capability_report(request, lambda item, check: True)
        domains = {}
        probe.accepted(request, report, report["torch"], domains=domains)
        self.assertEqual(domains["conversion/cast"]["float32|float64"], ["dense", "empty", "strided"])

    def test_profile_trials_exercise_independent_geometries(self):
        import probe_aten_types as probe

        for platform in ("nvidia", "cambricon", "metax", "hygon", "ascend"):
            for item in probe.plan(ROOT, platform)["items"]:
                if probe._domain(item) == "empty":
                    continue
                trials = list(probe.trials(item))
                for layout in ("dense", "strided"):
                    shapes = {tuple(tuple(form["case"][s]["shape"]) for s in item["slots"])
                              for _, domain, form, precise in trials if domain == layout and not precise}
                    self.assertGreaterEqual(len(shapes), 2, (platform, item["key"], layout))
                if "float64" in item["types"]:
                    self.assertEqual(len(trials), 2 * sum(precise for *_, precise in trials))

    def test_scalar_arguments_use_the_declared_abi(self):
        import probe_aten_types as probe

        request = probe.plan(ROOT, "ascend")
        fixture = next(t for t in request["items"] if t["key"] == "creation/fill")
        self.assertIs(type(fixture["case"]["attributes"]["value"]), int)
        self.assertIs(type(probe._attributes(fixture)["value"]), float)
        self.assertEqual(probe._attributes(fixture)["value"], fixture["case"]["attributes"]["value"])

    def test_storage_diagnostics(self):
        import probe_aten_types as probe
        try:
            import torch
        except ImportError:
            self.skipTest("optional host-side Torch control")
        tensor = dict(shape=[2], strides=[2], expected=[1., 71., 2.])
        raw = torch.nn.functional.pad(torch.tensor(tensor["expected"], dtype=torch.float64).view(torch.uint8),
                                      (32, 32), value=165)
        for byte, code in [(0, "prefix_canary"), (-1, "suffix_canary"), (40, "padding_modified"),
                           (32, "numeric_mismatch")]:
            actual = raw.clone()
            actual[byte] ^= 1
            with self.assertRaisesRegex(probe.Mismatch, code):
                probe._compare(torch, "out", dict(tensor, atol=0), actual, raw, torch.float64, False)
        actual = raw.clone()
        raw[32] ^= 1
        with self.assertRaisesRegex(probe.Mismatch, "matches_fp32_roundtrip"):
            probe._compare(torch, "out", tensor, actual, raw, torch.float64, True)
        with self.assertRaisesRegex(probe.Mismatch, "input_modified"):
            probe._compare(torch, "input", {}, actual, raw, torch.float64, False)

    def test_host_golden_keeps_independent_output_storage(self):
        import probe_aten_types as probe
        try:
            import torch
        except ImportError:
            self.skipTest("optional host-side Torch control")
        case = next(item for item in probe.plan(ROOT, "ascend")["items"]
                    if item["key"] == "movement/copy" and item["types"][0] == "float64")
        for _, _, form, precise in probe.trials(case):
            probe.execute(torch, torch.device("cpu"), form, precision=precise)
        case["case"]["out"]["expected"][0] += 1
        with self.assertRaisesRegex(probe.Mismatch, "numeric_mismatch"):
            probe.execute(torch, torch.device("cpu"), case)

    def test_precision_restrictions(self):
        ctx = self._vendor_sdk("cambricon", 12)
        self._typed_sdk()
        ctx.enabled.clear()
        ctx.enabled.update(("activation/gelu_backward", "movement/tril", "movement/triu"))
        text = ctx.run()
        self.assertFalse(ctx.missing)
        for k in ("movement/tril", "movement/triu"):
            self.assertTrue({"uint8", "int64"} <= set(ctx.metadata["typed_exclusions"][k]))
        self.assertIn("attrs.tanh_approximation && args.input.dtype() != DataType::kFloat16", text)
        ctx.device = "cpu"
        ctx.enabled.add("conversion/cast")
        text = ctx.run()
        self.assertIn("!args.input.IsContiguous()", text)
        self.assertIn("view(args.input).view(out.sizes())", text)
        self.assertNotIn("DataType::kInt64", text)

    def test_catalog_contracts(self):
        ctx = self.ctx
        keys = adapter.catalog()
        self.assertEqual(len(set(keys)), len(keys))
        ctx.enabled.update(keys)
        self._typed_sdk()
        for key in adapter._unary():
            name = key.split("/")[-1]
            symbol = {"is_nan": "isnan", "is_inf": "isinf"}.get(name, name)
            (ctx.headers / (symbol + ".h")).write_text(
                f"inline at::Tensor & {symbol}_out(at::Tensor &out, const at::Tensor &self);",
                encoding="utf-8")
        text = ctx.run()
        self.assertEqual(text, ctx.run())
        self.assertFalse(ctx.missing)
        self.assertEqual([key for _, contracts in ctx.units.values() for key in contracts], keys)
        self.assertIn("contracts::IsInf, static_cast<OutFirst>(&at::isinf_out)", text)
        self.assertEqual(text.count("INFINIOPS_IMPLEMENTATION(GROUP,"), len(ctx.units))
        self.assertNotIn("ATen/ATen.h", text)
        self.assertNotIn("relu", text)

    def test_detect_out_variants_and_reject_incompatible_overloads(self):
        ctx = self.ctx
        self.assertFalse(ctx.run())
        self.assertIn(ctx.headers, ctx.watched)
        self.assertIn("missing", ctx.missing["activation/tanh"])
        header = ctx.headers / "tanh.h"
        header.write_text("""
            // Tensor & tanh_out(Tensor & out, const Tensor & self)
            Tensor tanh(const Tensor & self);
            Tensor & tanh_out(Tensor & out, const Tensor & self, int64_t decimals);
            Tensor & tanh_outf(Tensor & self, Tensor & out);""", encoding="utf-8")
        self.assertFalse(ctx.run())
        self.assertIn("signature", ctx.missing["activation/tanh"])
        header.write_text("inline Tensor& tanh_outf(\n const Tensor &self, Tensor & out);",
                          encoding="utf-8")
        self.assertIn("static_cast<OutLast>(&at::tanh_outf)", ctx.run())
        self.assertIn(header, ctx.watched)
        self.assertEqual(ctx.metadata["torch_version"], "2.6.1")

    def test_forwarding_version_header(self):
        ctx = self.ctx
        redirected = ctx.sdk / "include/torch/headeronly/version.h"
        redirected.parent.mkdir(parents=True)
        redirected.write_text(ctx.version.read_text(encoding="utf-8")
                              .replace("MINOR 6", "MINOR 11").replace("PATCH 1", "PATCH 0"),
                              encoding="utf-8")
        ctx.version.write_text("#include <torch/headeronly/version.h>", encoding="utf-8")
        ctx.run()
        self.assertEqual(ctx.metadata["torch_version"], "2.11.0")
        self.assertTrue({ctx.version, redirected} <= ctx.watched)

    def test_backend_release_filter(self):
        ctx = self.ctx
        (ctx.headers / "tanh.h").write_text(
            "Tensor& tanh_out(Tensor &out, const Tensor &input);", encoding="utf-8")
        limit = dict(contract="activation/tanh", device="metax", version="2.6.1",
                     exclude=["float16"], reason="test unsupported input")
        ctx.limits.write_text(json.dumps([limit]), encoding="utf-8")
        self.assertNotIn("DataType::kFloat16", ctx.run())
        ctx.device = "metax"
        self.assertIn("DataType::kFloat16", ctx.run())
        limit["version"] = "2.11.0"
        ctx.limits.write_text(json.dumps([limit]), encoding="utf-8")
        self.assertNotIn("DataType::kFloat16", ctx.run())
        ctx.version.unlink()
        self.assertIn("DataType::kFloat16", ctx.run())
        limit["exclude"] = ["float16", "float32", "bfloat16"]
        ctx.limits.write_text(json.dumps([limit]), encoding="utf-8")
        self.assertFalse(ctx.run())
        self.assertIn("disabled", ctx.missing["activation/tanh"])
        limit["exclude"] = ["nonexistent"]
        ctx.limits.write_text(json.dumps([limit]), encoding="utf-8")
        with self.assertRaises(ValueError):
            ctx.run()

    def _vendor_sdk(self, device, minor):
        ctx = self.ctx
        ctx.device = device
        ctx.version.write_text(
            f"#define TORCH_VERSION_MAJOR 2\n#define TORCH_VERSION_MINOR {minor}\n"
            "#define TORCH_VERSION_PATCH 0\n", encoding="utf-8")
        ctx.limits.write_text(SCRIPT.with_name("limits.json").read_text(encoding="utf-8"),
                              encoding="utf-8")
        ctx.enabled.update(adapter._unary())
        for key in ctx.enabled:
            name = key.split("/")[-1]
            symbol = {"is_nan": "isnan", "is_inf": "isinf"}.get(name, name)
            (ctx.headers / (symbol + ".h")).write_text(
                f"inline at::Tensor & {symbol}_out(at::Tensor &out, const at::Tensor &self);",
                encoding="utf-8")
        return ctx

    def test_vendor_exclusions_and_verified_composite_dispatch(self):
        for device, minor, blocked in (
                ("cambricon", 12, {"digamma", "i0", "lgamma", "sinc"}),
                ("ascend", 11, {"digamma", "i0", "lgamma"})):
            with self.subTest(device=device):
                ctx = self._vendor_sdk(device, minor)
                text = ctx.run()
                self.assertEqual(set(ctx.missing), {"arithmetic/" + n for n in blocked})
                for name in blocked:
                    self.assertNotIn(f"&at::{name}_out", text)
                    reason = ctx.missing["arithmetic/" + name]
                    self.assertIn("CPU", reason)
                for name in ("asin", "acos"):
                    self.assertIn(f"&at::{name}_out", text)
                    self.assertEqual(f"&at::{name}_out), DataType::kFloat32" in text,
                                     device == "ascend")
                self.assertEqual(text.count("AccurateArc<"), 2 if device == "ascend" else 0)
                self.assertEqual('#include "inverse_trig.h"' in text, device == "ascend")
                self.assertIn('has_device_out("aten::tanh", false)', text)
                self.assertIn('has_device_out("aten::isinf", true)', text)
                self.assertIn("DataType::kFloat64", text)
                self.assertEqual(text.count("&at::"), len(ctx.enabled) - len(blocked))
                self.assertNotIn("compositions", ctx.metadata)
                ctx.version.unlink()
                unknown = ctx.run()
                self.assertEqual(unknown.count("&at::"), len(ctx.enabled) - len(blocked))
                self.assertNotIn(", true);", unknown)

    def test_other_release_needs_actual_device_registration(self):
        ctx = self._vendor_sdk("ascend", 12)
        text = ctx.run()
        self.assertFalse(ctx.missing)
        self.assertIn("&at::asin_out", text)
        self.assertNotIn("AccurateArc<", text)
        self.assertIn('has_device_out("aten::digamma", false)', text)
        self.assertIn('has_device_out("aten::isinf", false)', text)
        self.assertNotIn("DataType::kFloat64", text)

    def test_explicit_request_for_blocked_mapping_fails(self):
        for device, minor, symbol in (("cambricon", 12, "sinc"), ("ascend", 11, "lgamma")):
            with self.subTest(device=device):
                ctx = self._vendor_sdk(device, minor)
                output = ctx.root / "output"
                result = subprocess.run([
                    sys.executable, "-B", str(ROOT / "tools/generate_providers.py"),
                    "--contracts", str(ctx.contracts), "--sdk", str(ctx.sdk),
                    "--adapter", str(SCRIPT), "--device", device, "--output", str(output),
                    "--only", "arithmetic/" + symbol], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("requested provider unavailable", result.stderr)
                self.assertIn(f"aten::{symbol}.out", result.stderr)
                self.assertFalse(output.exists())

    def test_changed_contract_fails_closed(self):
        ctx = self.ctx
        contract = json.loads((ctx.contracts / "activation/tanh.json").read_text(encoding="utf-8"))
        contract["signature"] = ["input", "bias", {"write": "out"}]
        ctx.contracts = ctx.root
        path = ctx.contracts / "activation/tanh.json"
        path.parent.mkdir()
        path.write_text(json.dumps(contract), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "contract change"):
            ctx.run()


if __name__ == "__main__":
    unittest.main()
