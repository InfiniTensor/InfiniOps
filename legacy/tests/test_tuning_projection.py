"""Check coverage and fail-closed behavior against the actual frozen catalog."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


project = load("legacy/tuning/project.py")


class ProjectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = load("legacy/tools/generate_compat.py")
        entries = compiler.mapped_entries(
            ROOT / "legacy/frozen/infiniops-1ca4777", fixed_inputs() / "source-manifest.json",
            sorted((ROOT / "legacy/lm/mappings").rglob("*.json")))
        cls.contracts = sorted((ROOT / "contracts").rglob("*.json"))
        with tempfile.TemporaryDirectory() as out:
            cls.catalog = compiler.generate(
                ROOT / "legacy/frozen/infiniops-1ca4777", entries, Path(out) / "include",
                contract_catalog=cls.contracts,
                compatibility_maps=sorted((ROOT / "legacy/lm/mappings").glob("*.json")))

    def test_all_native_overloads(self):
        code, report = project.generate(self.catalog, self.contracts)
        self.assertEqual(report["counts"], {"generated": 59, "unsupported": 4})
        self.assertEqual(code.count("struct ProjectedRoute<"), 59)
        self.assertIn("RmsNormOverload1>", code)
        self.assertIn("std::get<7>(args), std::get<8>(args)};", code)
        self.assertIn("std::tie(attrs.full_fp32) = saved;", code)
        self.assertIn("projection_equal(std::get<", code)
        self.assertIn("std::numeric_limits<int64_t>", code)

    def test_normalized_contract_drives_projection(self):
        source = ROOT / "contracts/activation/silu.json"
        fields = load("tools/generate_contracts.py").read_contract(source)
        short = {k: fields[k] for k in ("id", "version", "dtypes", "output_aliasing", "semantics", "limits")}
        short["elementwise"] = "unary"
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "short.json"
            path.write_text(json.dumps(short), encoding="utf-8")
            expected = project.generate(self.catalog, [source])
            self.assertGreater(expected[1]["counts"].get("generated", 0), 0)
            self.assertEqual(project.generate(self.catalog, [path]), expected)
            with self.assertRaisesRegex(ValueError, "duplicate catalog identity"):
                project.generate(self.catalog, [source, path])

    def test_selection_is_per_contract(self):
        code, report = project.generate(self.catalog, [ROOT / "contracts/normalization/rms_norm.json"])
        self.assertEqual(report["counts"], {"generated": 2, "disabled": 57, "unsupported": 4})
        self.assertNotIn("gemm/projection.h", code)
        self.assertNotIn("attrs.eps =", code.split("struct ProjectedRoute<Concrete, RmsNormOverload1>")[1])

        self.assertIn("projects_invocation<RmsNormOverload0, RmsNormOverload1>", code)
        self.assertIn("projects_invocation<RmsNormOverload1, RmsNormOverload0>", code)
        self.assertIn("route.run(ctx, inputs, prepared)", code)
        self.assertNotIn("projects_invocation<AddOverload", project.generate(self.catalog, self.contracts)[0])

    @unittest.skipUnless((ROOT / "legacy/infini_tensor/shared-inventory.json").is_file(),
                         "Tensor inventory not packaged")
    def test_shared_projections_leave_the_receiving_facade_unchanged(self):
        compiler = load("legacy/tools/generate_compat.py")
        profile = ROOT / "legacy/infini_tensor"
        frozen = ROOT / "legacy/frozen/infiniops-f43ba8c"
        entries = [entry for inventory in ("legacy-inventory", "shared-inventory")
                   for entry in json.loads((profile / (inventory + ".json")).read_bytes())["profile"]["entries"]]
        maps = sorted((ROOT / "legacy/lm/mappings").glob("*.json"))
        rms = [ROOT / "contracts/normalization/rms_norm.json"]
        with tempfile.TemporaryDirectory() as out:
            def emit(name, paths=(), specs=()):
                folder = Path(out) / name
                catalog = compiler.generate(
                    ROOT / "legacy/frozen/infiniops-1ca4777", entries, folder / "include",
                    additional_source=frozen, declaration_overrides=frozen / "shared-replacements",
                    fixed_cpu_slots=json.loads((profile / "cpu-aten-slots.json").read_bytes()),
                    projection_maps=paths, contract_catalog=specs)
                files = {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*")
                         if p.suffix in (".h", ".cc", ".cmake")}
                return files, project.generate(catalog, specs)

            baseline, _ = emit("plain")
            files, (code, report) = emit("rms", maps, rms)
            self.assertEqual(files, baseline)
            self.assertEqual(report["counts"]["generated"], 2)
            self.assertIn("projects_invocation<RmsNormOverload0, RmsNormOverload1>", code)
            self.assertIn("if (slot != 0) return;", code)
            self.assertNotIn("CanonicalMapping", code)

            files, (_, report) = emit("all", maps, self.contracts)
            self.assertEqual(files, baseline)
            # Same class name, different frozen header. Conversions without
            # the originating adapter also stay on the receiving product.
            rows = report["overloads"]
            self.assertTrue(any(r["key"].startswith("infini.compat.mul@") and
                                r["status"] == "unmapped" for r in rows))
            self.assertTrue(any(r.get("reason") == "requires_native_adapter" for r in rows))

    def test_uncertified_inverse_and_stale_contract(self):
        row = copy.deepcopy(next(row for row in self.catalog if row["dynamic_arguments"]))
        row["dynamic_arguments"].pop()
        _, report = project.generate([row], self.contracts)
        self.assertEqual(report["overloads"][0]["reason"], "dynamic_argument_mismatch")
        row["canonical_contract"]["hash"] = "stale"
        with self.assertRaisesRegex(ValueError, "stale canonical contract"):
            project.generate([row], self.contracts)


if __name__ == "__main__":
    unittest.main()
