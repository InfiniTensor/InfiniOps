from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs
sys.path.insert(0, str(ROOT / "legacy/tools"))
# The private generator is tested from its owning source directory.
import prepare_native_copy as module  # noqa: E402

NATIVE = fixed_inputs()
DECL = ROOT / "legacy/frozen/infiniops-1ca4777"
LOCK = ROOT / "profiles/infini_lm/inputs/stack.lock.json"
RECIPE = ROOT / "legacy/lm/adapters/copy/recipe.json"


class CopyPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.output = self.directory / "generated"

    def prepare(
        self,
        enabled=True,
        devices=("cpu", "nvidia"),
        recipe=RECIPE,
        output=None,
        lock=LOCK,
    ):
        return module.prepare(
            NATIVE, DECL, lock, recipe, output or self.output, enabled, devices
        )

    def test_enabled_and_disabled_are_complete_and_leave_inputs_alone(self):
        inputs = {
            n: (NATIVE / n).read_bytes() for n in module.read(RECIPE)["native_inputs"]
        }
        audit = self.prepare()
        self.assertTrue(audit["enabled"])
        self.assertFalse(audit["selection_or_default_changed"])
        for name, value in audit["generated"].items():
            self.assertEqual(module.digest((self.output / name).read_bytes()), value)
        adapted = (self.output / "lm_copy_cuda.h").read_text()
        nvidia = (self.output / "native/cuda/nvidia/ops/copy/kernel.h").read_text()
        self.assertIn("::LmCudaCopySharedMetadata;", nvidia)
        self.assertNotIn("::CudaCopy;", nvidia)
        original = inputs[module.CUDA].decode()
        begin = "  void operator()"
        self.assertEqual(
            adapted[adapted.index(begin) : adapted.index("\n private:")],
            original[original.index(begin) : original.index("\n private:")],
        )
        for name, data in inputs.items():
            self.assertEqual((NATIVE / name).read_bytes(), data)
        foreign = self.output / "keep.txt"
        foreign.write_text("caller file")
        first = (self.output / "copy-execution-audit.json").read_bytes()
        self.prepare()
        self.assertEqual(
            (self.output / "copy-execution-audit.json").read_bytes(), first
        )
        self.assertFalse(self.prepare(False)["enabled"])
        for name in audit["generated"]:
            self.assertFalse((self.output / name).exists())
        self.assertEqual(foreign.read_text(), "caller file")
        self.assertTrue(self.prepare()["enabled"])

    def test_cpu_recipe_does_not_emit_cuda_dependencies(self):
        audit = self.prepare(devices=("cpu",))
        self.assertFalse(audit["enabled"])
        self.assertEqual(audit["generated"], {})
        self.assertFalse((self.output / "lm_copy_cuda.h").exists())

    def test_wrong_revision_and_source_hash_are_rejected_before_output(self):
        recipe = self.directory / "recipe.json"
        value = module.read(RECIPE)
        value["revision"] = "0" * 40
        recipe.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            self.prepare(recipe=recipe)
        self.assertFalse(self.output.exists())
        value = module.read(RECIPE)
        value["native_inputs"][module.CUDA] = "0" * 64
        recipe.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.prepare(recipe=recipe)
        self.assertFalse(self.output.exists())

    def test_recipe_cannot_choose_another_path_or_incomplete_input_set(self):
        for changed in (
            {"../outside": "0" * 64},
            {module.CUDA: module.read(RECIPE)["native_inputs"][module.CUDA]},
        ):
            value = module.read(RECIPE)
            value["native_inputs"] = changed
            recipe = self.directory / "recipe.json"
            recipe.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                self.prepare(recipe=recipe)
        self.assertFalse(self.output.exists())

    def test_source_collision_and_ambiguous_rewrite_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside source"):
            self.prepare(output=NATIVE / "adapters/forbidden-output")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            module.derive_cuda(
                (NATIVE / module.CUDA)
                .read_bytes()
                .replace(
                    b"class CudaCopy : public Copy {",
                    b"class AnotherCopy : public Copy {",
                )
            )

    def test_off_never_trusts_a_modified_cleanup_manifest(self):
        self.prepare()
        outside = self.directory / "outside.txt"
        outside.write_text("keep")
        (self.output / ".generated-files.json").write_text(
            json.dumps(["../outside.txt"])
        )
        self.prepare(False)
        self.assertEqual(outside.read_text(), "keep")

    def test_symlink_output_is_rejected(self):
        other = self.directory / "other"
        other.mkdir()
        try:
            self.output.symlink_to(other, target_is_directory=True)
        except OSError:
            self.skipTest("local OS does not allow symlink creation")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.prepare()
        self.assertEqual(list(other.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
