import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs


def module(name):
    tools = ROOT / ("legacy/tools" if name == "generate_native_registration" else "tools")
    spec = importlib.util.spec_from_file_location(name, tools / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class NativeRmsAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.native, self.public = self.root / "native", self.root / "public"
        self.recipe = self.native / "adapters/rms_norm/recipe.json"
        self.output = self.root / "generated"
        self.lock = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
        self.tool = module("prepare_native_rms")
        self.registration = module("generate_native_registration")
        recipe = json.loads(
            (ROOT / "legacy/lm/adapters/rms_norm/recipe.json").read_text()
        )
        for scope, origin, target in (
            ("native_inputs", fixed_inputs(), self.native),
            ("public_inputs", ROOT / "legacy/frozen/infiniops-1ca4777", self.public),
        ):
            for name in recipe[scope]:
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin / name, target / name)
        shutil.copyfile(
            fixed_inputs() / "source-manifest.json",
            self.native / "source-manifest.json",
        )
        shutil.copytree(ROOT / "legacy/lm/adapters/rms_norm", self.native / "adapters/rms_norm")

    def prepare(self, devices=("cpu", "nvidia"), enabled=True, prepared_metadata=True):
        return self.tool.prepare(
            self.native,
            self.public,
            self.lock,
            self.recipe,
            self.output,
            list(devices),
            enabled,
            prepared_metadata,
        )

    def test_fixed_inputs_body_preservation_and_private_types(self):
        audit = self.prepare()
        self.assertEqual(audit["enabled"], True)
        self.assertEqual(len(audit["original_inputs"]), 5)
        self.assertEqual(len(audit["generated"]), 4)
        self.assertEqual(audit["version"], 2)
        self.assertTrue(audit["prepared_metadata_enabled"])
        cpu = (self.output / "lm_rms_cpu.h").read_text()
        self.assertIn("class INFINIOPS_INTERNAL LmRmsCpuAdapter", cpu)
        self.assertIn("using LmRmsPreparedMetadata::LmRmsPreparedMetadata;", cpu)
        self.assertIn("void run(const Input input", cpu)
        self.assertIn("void Compute(const Input input", cpu)
        original = (self.native / "src/native/cpu/ops/rms_norm/rms_norm.h").read_text()
        self.assertEqual(
            self.tool.body(original, "void Compute("),
            self.tool.body(cpu, "void Compute("),
        )
        cuda = (self.output / "lm_rms_cuda.h").read_text()
        original = (self.native / "src/native/cuda/ops/rms_norm/kernel.h").read_text()
        self.assertEqual(
            self.tool.body(original, "void operator()("),
            self.tool.body(cuda, "void run("),
        )
        self.assertIn("using LmRmsPreparedMetadata::LmRmsPreparedMetadata;", cuda)
        self.assertNotIn("Input input_", cuda)
        self.assertNotIn("BorrowedTensor input_", cpu)
        nvidia = (self.output / "lm_rms_nvidia.h").read_text()
        original = (
            self.native / "src/native/cuda/nvidia/ops/rms_norm/kernel.h"
        ).read_text()
        self.assertEqual(
            self.tool.body(original, "void operator()(").replace(
                "Base::operator()", "Base::run"
            ),
            self.tool.body(nvidia, "void run("),
        )
        self.assertIn("if (out.numel() == 0) return;", nvidia)
        self.assertIn("run(Input(input), Input(weight), eps, Input(out));", nvidia)
        self.assertEqual(
            self.tool.body(original, "bool capture_safe()"),
            self.tool.body(nvidia, "bool capture_safe()"),
        )
        for text in (cpu, nvidia):
            self.assertIn("void run_short(", text)
            self.assertEqual(
                self.tool.body(text, "void run_short("),
                "{\n    run(input, weight, eps_, out);\n  }",
            )
            self.assertNotIn("static_cast<const RmsNorm", text)

    def test_private_metadata_is_exact_owning_base_and_reference_constructors(self):
        audit = self.prepare()
        source = (self.public / "src/base/rms_norm.h").read_text()
        generated = (self.output / "lm_rms_prepared_metadata.h").read_text()
        self.assertIn("LmRmsPreparedMetadata : public OperatorBase", generated)
        self.assertNotIn("Operator<RmsNorm>", generated)
        self.assertIn("return Key::supports(args...);", generated)
        self.assertNotIn("Tensor &input_", generated)
        self.assertIn(
            "LmRmsPreparedMetadata(const Tensor &input, const Tensor &weight, float eps, const Tensor &out)",
            generated,
        )
        self.assertIn(
            "LmRmsPreparedMetadata(const Tensor &input, const Tensor &weight, const Tensor &out)",
            generated,
        )
        self.assertIn(": LmRmsPreparedMetadata{input, weight, 1e-6f, out}", generated)
        for first, last in (
            ("      : input_shape_", "\n\n  "),
            (" protected:", "\n};"),
        ):
            self.assertEqual(
                self.tool.section(source, first, last),
                self.tool.section(generated, first, last),
            )
        fields = self.tool.section(generated, " protected:", "\n};")
        self.assertEqual(fields.count(";"), 9)
        record = audit["generated"]["lm_rms_prepared_metadata.h"]
        self.assertEqual(record["source_sha256"], self.tool.BASE_HASH)
        self.assertEqual(len(record["transformations"]), 6)
        self.assertEqual(
            set(record["preserved_body_sha256"]),
            {"initializer_and_assertion", "nine_owning_fields"},
        )

    def test_preparation_switch_and_disabled_adapter_have_explicit_effective_audit(
        self,
    ):
        first = self.prepare()
        original = {
            name: (self.output / name).read_bytes() for name in first["generated"]
        }
        sentinel = self.output / "user.txt"
        sentinel.write_text("keep")
        for borrowed in (True, False):
            for prepared in (True, False):
                with self.subTest(borrowed=borrowed, prepared=prepared):
                    audit = self.prepare(enabled=borrowed, prepared_metadata=prepared)
                    self.assertIs(audit["prepared_metadata_requested"], prepared)
                    self.assertIs(
                        audit["prepared_metadata_enabled"], borrowed and prepared
                    )
                    self.assertEqual(
                        (self.output / "lm_rms_prepared_metadata.h").exists(),
                        borrowed and prepared,
                    )
                    self.assertIs(
                        self.registration.rms_adapter_enabled(
                            self.output / "rms-execution-audit.json", ["cpu", "nvidia"]
                        ),
                        borrowed,
                    )
                    if borrowed:
                        cpu = (self.output / "lm_rms_cpu.h").read_text()
                        self.assertIn(
                            "using LmRmsPreparedMetadata::LmRmsPreparedMetadata;"
                            if prepared
                            else "using RmsNorm::RmsNorm;",
                            cpu,
                        )
                    else:
                        self.assertEqual(audit["generated"], {})
        self.prepare()
        self.assertEqual(
            original, {name: (self.output / name).read_bytes() for name in original}
        )
        self.assertEqual(sentinel.read_text(), "keep")

    def test_configuration_switch_removes_only_owned_files_and_reuses_mtime(self):
        self.prepare()
        sentinel = self.output / "user-note.txt"
        sentinel.write_text("keep")
        cpu = self.output / "lm_rms_cpu.h"
        os.utime(cpu, ns=(1_000_000_000, 1_000_000_000))
        self.prepare()
        self.assertEqual(cpu.stat().st_mtime_ns, 1_000_000_000)
        self.prepare(("cpu",))
        self.assertTrue(cpu.exists())
        self.assertFalse((self.output / "lm_rms_cuda.h").exists())
        self.assertFalse((self.output / "lm_rms_nvidia.h").exists())
        audit = self.prepare(("cpu",), False)
        self.assertFalse(cpu.exists())
        self.assertFalse(audit["enabled"])
        self.assertEqual(audit["generated"], {})
        self.prepare(("cpu",), True)
        self.assertTrue(cpu.exists())
        self.assertEqual(sentinel.read_text(), "keep")

    def test_changed_native_or_public_input_rejected_before_output_changes(self):
        self.prepare()
        before = {p.name: p.read_bytes() for p in self.output.iterdir()}
        recipe = json.loads(self.recipe.read_text())
        for scope, root in (
            ("native_inputs", self.native),
            ("public_inputs", self.public),
        ):
            for name in recipe[scope]:
                with self.subTest(input=name):
                    path = root / name
                    original = path.read_bytes()
                    path.write_bytes(original + b"// changed\n")
                    with self.assertRaisesRegex(ValueError, "hash differs"):
                        self.prepare()
                    self.assertEqual(
                        before, {p.name: p.read_bytes() for p in self.output.iterdir()}
                    )
                    path.write_bytes(original)

    def test_recipe_cannot_reauthorize_changed_source_against_fixed_lock(self):
        recipe = json.loads(self.recipe.read_text())
        name = "src/native/cpu/ops/rms_norm/rms_norm.h"
        changed = (self.native / name).read_bytes() + b"// changed\n"
        (self.native / name).write_bytes(changed)
        recipe["native_inputs"][name] = self.tool.digest(changed)
        self.recipe.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_invalid_recipe_protocol_and_duplicate_keys_rejected(self):
        original = self.recipe.read_text()
        for field, value in (
            ("transformation_version", 1),
            ("version", 1),
            ("default_prepared_metadata", False),
            ("operator", "Mul"),
            ("default_enabled", False),
            ("unknown", 1),
        ):
            with self.subTest(field=field):
                recipe = json.loads(original)
                recipe[field] = value
                self.recipe.write_text(json.dumps(recipe))
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    self.prepare()
        self.recipe.write_text('{"version":1,"version":2}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            self.prepare()

    def test_preparation_protocol_and_generated_set_fail_closed(self):
        audit = self.prepare()
        path = self.output / "rms-execution-audit.json"
        for field, value in (
            ("prepared_metadata_enabled", False),
            ("prepared_metadata_requested", 1),
            ("preparation_base_sha256", "bad"),
            ("qualified_short_overload_hash", "bad"),
            ("version", 1),
        ):
            with self.subTest(field=field):
                changed = dict(audit, **{field: value})
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    self.registration.rms_adapter_enabled(path, ["cpu", "nvidia"])
        changed = dict(audit)
        changed["generated"] = dict(audit["generated"])
        del changed["generated"]["lm_rms_prepared_metadata.h"]
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "Missing/stale"):
            self.registration.rms_adapter_enabled(path, ["cpu", "nvidia"])
        path.write_text(json.dumps(audit))
        (self.output / "lm_rms_prepared_metadata.h").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "differs from its audit"):
            self.registration.rms_adapter_enabled(path, ["cpu", "nvidia"])
        for bad in (1, "OFF", None):
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.prepare(prepared_metadata=bad)

    def test_private_preparation_refuses_any_changed_base_bytes(self):
        original = (self.public / "src/base/rms_norm.h").read_bytes()
        for text in (
            original + b"\n",
            original.replace(b"1e-6f", b"2e-6f"),
            original.replace(b"Tensor::Shape", b"Tensor::ShapeView"),
        ):
            with self.assertRaisesRegex(ValueError, "Unreviewed RMS preparation base"):
                self.tool.derive_prepared_metadata(text)

    def test_bounded_transform_does_not_silently_accept_zero_or_two_matches(self):
        raw = (self.native / "src/native/cpu/ops/rms_norm/rms_norm.h").read_bytes()
        for changed in (
            raw.replace(b"void Compute(", b"void Renamed("),
            raw
            + b"\n  void Compute(const Tensor input, const Tensor weight, float eps,\n               Tensor out) const {",
        ):
            with self.assertRaisesRegex(ValueError, "transformation matches"):
                self.tool.derive("cpu", changed)

    def test_bad_ownership_cannot_remove_arbitrary_files(self):
        self.prepare()
        outside = self.root / "keep.txt"
        outside.write_text("keep")
        ownership = self.output / ".generated-files.json"
        ownership.write_text('["../keep.txt"]')
        before = (self.output / "lm_rms_cpu.h").read_bytes()
        with self.assertRaisesRegex(ValueError, "ownership"):
            self.prepare(("cpu",), False)
        self.assertEqual(outside.read_text(), "keep")
        self.assertEqual((self.output / "lm_rms_cpu.h").read_bytes(), before)

    def test_only_two_original_rms_registration_units_change_in_64_inventory(self):
        self.prepare()
        manifest = self.native / "source-manifest.json"
        original = self.root / "original"
        adapted = self.root / "adapted"
        audit = self.output / "rms-execution-audit.json"
        self.assertEqual(
            self.registration.generate(manifest, original, ["cpu", "nvidia"]), 64
        )
        self.assertEqual(
            self.registration.generate(
                manifest, adapted, ["cpu", "nvidia"], rms_adapter_audit=audit
            ),
            64,
        )
        changed = []
        for path in original.glob("*.cu"):
            if path.read_bytes() != (adapted / path.name).read_bytes():
                changed.append(path.name)
        self.assertEqual(
            sorted(changed),
            [
                "register_lm_native_cpu_rms_norm_0.cu",
                "register_lm_native_nvidia_rms_norm_0.cu",
            ],
        )
        for device, concrete in (("cpu", "Cpu"), ("nvidia", "Nvidia")):
            text = (adapted / f"register_lm_native_{device}_rms_norm_0.cu").read_text()
            self.assertIn(f"add<lm_rms::{concrete}>", text)
            self.assertEqual(text.count(f'"lm.native.{device}.rms_norm.0"'), 1)
        self.assertEqual(
            (original / "lm_native_registry.cc").read_bytes(),
            (adapted / "lm_native_registry.cc").read_bytes(),
        )
        self.prepare(enabled=False)
        self.registration.generate(
            manifest, adapted, ["cpu", "nvidia"], rms_adapter_audit=audit
        )
        for path in original.iterdir():
            self.assertEqual(path.read_bytes(), (adapted / path.name).read_bytes())

    def test_tampered_derived_header_rejected_at_registration(self):
        self.prepare()
        with (self.output / "lm_rms_cpu.h").open("a") as stream:
            stream.write("// tampered\n")
        with self.assertRaisesRegex(ValueError, "differs from its audit"):
            self.registration.generate(
                self.native / "source-manifest.json",
                self.root / "registrations",
                ["cpu", "nvidia"],
                rms_adapter_audit=self.output / "rms-execution-audit.json",
            )

    def test_extra_or_changed_rms_slot_is_not_adapted_implicitly(self):
        self.prepare()
        manifest = self.native / "source-manifest.json"
        data = json.loads(manifest.read_text())
        for entry in data["providers"]:
            if entry["operator"] == "rms_norm" and entry["device"] == "cpu":
                entry["slot"] = 1
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "unchanged single original slot"):
            self.registration.generate(
                manifest,
                self.root / "registrations",
                ["cpu", "nvidia"],
                rms_adapter_audit=self.output / "rms-execution-audit.json",
            )


if __name__ == "__main__":
    unittest.main()
