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


class NativeAddAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.native, self.public = self.root / "native", self.root / "public"
        self.recipe = self.native / "adapters/add/recipe.json"
        self.output = self.root / "generated"
        self.lock = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
        self.tool = module("prepare_native_add")
        self.registration = module("generate_native_registration")
        recipe = json.loads(
            (ROOT / "legacy/lm/adapters/add/recipe.json").read_text()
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
        shutil.copytree(ROOT / "legacy/lm/adapters/add", self.native / "adapters/add")

    def prepare(self, devices=("cpu", "nvidia"), enabled=True):
        return self.tool.prepare(
            self.native,
            self.public,
            self.lock,
            self.recipe,
            self.output,
            list(devices),
            enabled,
        )

    def test_fixed_inputs_body_preservation_and_private_types(self):
        audit = self.prepare()
        self.assertEqual(audit["enabled"], True)
        self.assertEqual(len(audit["original_inputs"]), 5)
        self.assertEqual(len(audit["generated"]), 3)
        cpu = (self.output / "lm_add_cpu.h").read_text()
        self.assertIn("class INFINIOPS_INTERNAL LmAddCpuAdapter", cpu)
        self.assertIn("LmAddCpuAdapter(const Tensor input", cpu)
        self.assertIn("void run(const Input input", cpu)
        self.assertIn("void Compute(const Input input", cpu)
        original = (self.native / "src/native/cpu/ops/add/add.h").read_text()
        self.assertEqual(
            self.tool.body(original, "void Compute("),
            self.tool.body(cpu, "void Compute("),
        )
        cuda = (self.output / "lm_add_cuda.h").read_text()
        original = (self.native / "src/native/cuda/ops/add/kernel.h").read_text()
        self.assertEqual(
            self.tool.body(original, "void operator()("),
            self.tool.body(cuda, "void run("),
        )
        self.assertIn("CudaDeviceBuffer<Backend> metadata_", cuda)
        self.assertNotIn("Input input_", cuda)
        self.assertNotIn("BorrowedTensor input_", cpu)

    def test_configuration_switch_removes_only_owned_files_and_reuses_mtime(self):
        self.prepare()
        sentinel = self.output / "user-note.txt"
        sentinel.write_text("keep")
        cpu = self.output / "lm_add_cpu.h"
        os.utime(cpu, ns=(1_000_000_000, 1_000_000_000))
        self.prepare()
        self.assertEqual(cpu.stat().st_mtime_ns, 1_000_000_000)
        self.prepare(("cpu",))
        self.assertTrue(cpu.exists())
        self.assertFalse((self.output / "lm_add_cuda.h").exists())
        self.assertFalse((self.output / "lm_add_nvidia.h").exists())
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
        name = "src/native/cpu/ops/add/add.h"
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
            ("transformation_version", 2),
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

    def test_bounded_transform_does_not_silently_accept_zero_or_two_matches(self):
        raw = (self.native / "src/native/cpu/ops/add/add.h").read_bytes()
        for changed in (
            raw.replace(b"void Compute(", b"void Renamed("),
            raw + b"\n  Operator(const Tensor input, const Tensor other, Tensor out)\n",
        ):
            with self.assertRaisesRegex(ValueError, "transformation matches"):
                self.tool.derive("cpu", changed)

    def test_bad_ownership_cannot_remove_arbitrary_files(self):
        self.prepare()
        outside = self.root / "keep.txt"
        outside.write_text("keep")
        ownership = self.output / ".generated-files.json"
        ownership.write_text('["../keep.txt"]')
        before = (self.output / "lm_add_cpu.h").read_bytes()
        with self.assertRaisesRegex(ValueError, "ownership"):
            self.prepare(("cpu",), False)
        self.assertEqual(outside.read_text(), "keep")
        self.assertEqual((self.output / "lm_add_cpu.h").read_bytes(), before)

    def test_only_two_original_add_registration_units_change_in_64_inventory(self):
        self.prepare()
        manifest = self.native / "source-manifest.json"
        original = self.root / "original"
        adapted = self.root / "adapted"
        audit = self.output / "add-execution-audit.json"
        self.assertEqual(
            self.registration.generate(manifest, original, ["cpu", "nvidia"]), 64
        )
        self.assertEqual(
            self.registration.generate(manifest, adapted, ["cpu", "nvidia"], audit), 64
        )
        changed = []
        for path in original.glob("*.cu"):
            if path.read_bytes() != (adapted / path.name).read_bytes():
                changed.append(path.name)
        self.assertEqual(
            sorted(changed),
            ["register_lm_native_cpu_add_0.cu", "register_lm_native_nvidia_add_0.cu"],
        )
        for device, concrete in (("cpu", "Cpu"), ("nvidia", "Nvidia")):
            text = (adapted / f"register_lm_native_{device}_add_0.cu").read_text()
            self.assertIn(f"add<lm_add::{concrete}>", text)
            self.assertEqual(text.count(f'"lm.native.{device}.add.0"'), 1)
        self.assertEqual(
            (original / "lm_native_registry.cc").read_bytes(),
            (adapted / "lm_native_registry.cc").read_bytes(),
        )
        self.prepare(enabled=False)
        self.registration.generate(manifest, adapted, ["cpu", "nvidia"], audit)
        for path in original.iterdir():
            self.assertEqual(path.read_bytes(), (adapted / path.name).read_bytes())

    def test_tampered_derived_header_rejected_at_registration(self):
        self.prepare()
        with (self.output / "lm_add_cpu.h").open("a") as stream:
            stream.write("// tampered\n")
        with self.assertRaisesRegex(ValueError, "differs from its audit"):
            self.registration.generate(
                self.native / "source-manifest.json",
                self.root / "registrations",
                ["cpu", "nvidia"],
                self.output / "add-execution-audit.json",
            )

    def test_extra_or_changed_add_slot_is_not_adapted_implicitly(self):
        self.prepare()
        manifest = self.native / "source-manifest.json"
        data = json.loads(manifest.read_text())
        for entry in data["providers"]:
            if entry["operator"] == "add" and entry["device"] == "cpu":
                entry["slot"] = 1
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "unchanged single original slot"):
            self.registration.generate(
                manifest,
                self.root / "registrations",
                ["cpu", "nvidia"],
                self.output / "add-execution-audit.json",
            )


if __name__ == "__main__":
    unittest.main()
