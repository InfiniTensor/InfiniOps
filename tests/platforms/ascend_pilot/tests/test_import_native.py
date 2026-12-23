import hashlib
import os
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXAMPLE_PACKAGE = Path(__file__).resolve().parents[4] / "examples/platform_ascend_pilot"
FIXED_SOURCE = Path(os.environ.get(
    "INFINIOPS_TEST_OPS_SOURCE", EXAMPLE_PACKAGE.parents[1] / ".cache/sources/InfiniOps"))
PACKAGE = Path(__file__).resolve().parents[4] / "legacy/providers/ascend/locked_native"


class ImportNativeTests(unittest.TestCase):
    def test_locked_closure_and_changed_input_rejection(self):
        recipe = json.loads((PACKAGE / "native-inputs.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative, expected in recipe["files"].items():
                data = (FIXED_SOURCE / relative).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
                destination = root / "source" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            argv = [sys.executable, str(PACKAGE / "import_native.py"),
                    "--source", str(root / "source"), "--output", str(root / "generated"),
                    "--dependencies", str(root / "cmake-dependencies.txt")]
            result = subprocess.run(argv, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            if EXAMPLE_PACKAGE.is_dir():
                subprocess.run([sys.executable, str(EXAMPLE_PACKAGE / "import_native.py"),
                                *argv[2:]], check=True)
            audit = json.loads((root / "generated/source-audit.json").read_text())
            self.assertEqual(audit["files"], recipe["files"])
            self.assertEqual(
                (root / "cmake-dependencies.txt").read_text().splitlines(),
                [(root / "source" / relative).as_posix() for relative in recipe["files"]],
            )
            self.assertFalse((root / "generated/operator.h").exists())
            rotary = recipe["cann82_rope"]
            self.assertFalse((root / "generated" / Path(rotary["source"]).relative_to("src")).exists())
            source = root / "source" / rotary["source"]
            source.parent.mkdir(parents=True)
            source.write_bytes((FIXED_SOURCE / rotary["source"]).read_bytes())
            invalid_header = root / "wrong-aclnn-header.h"
            invalid_header.write_text("/* changed declaration */", encoding="utf-8")
            result = subprocess.run(
                argv + ["--cann82-rope-header", str(invalid_header),
                        "--cann82-opapi", str(root / "libopapi.so")],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend RoPE declaration mismatch", result.stderr)
            # RMSNorm is an optional transformed fixture. Check both modes and
            # ensure failed verification cannot overwrite the last good output.
            fixture = recipe["rms_row_copy_fixture"]["source"]
            generated = root / "generated" / Path(fixture).relative_to("src")
            self.assertFalse(generated.exists())
            original = root / "source" / fixture
            original.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes((FIXED_SOURCE / fixture).read_bytes())
            packed = argv + ["--coalesce-rms-rows"]
            result = subprocess.run(packed, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            before = generated.read_bytes()
            self.assertNotEqual(before, original.read_bytes())
            original.write_bytes(original.read_bytes() + b"\n// changed\n")
            result = subprocess.run(packed, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend RMSNorm fixture mismatch", result.stderr)
            self.assertEqual(generated.read_bytes(), before)

            mutated = root / "source" / next(iter(recipe["files"]))
            mutated.write_bytes(mutated.read_bytes() + b"\n// changed\n")
            result = subprocess.run(argv, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend source mismatch", result.stderr)

    def test_rotary_layout_matches_device_diagnostic(self):
        recipe = json.loads((PACKAGE / "native-inputs.json").read_text())["cann82_rope"]
        spec = importlib.util.spec_from_file_location("import_native", PACKAGE / "import_native.py")
        importer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(importer)
        source = importer.locked_bytes(FIXED_SOURCE / recipe["source"], recipe["source_sha256"], "RoPE")
        layout = importer.cann82_rotary_layout(source)
        self.assertEqual(hashlib.sha256(layout).hexdigest(), recipe["adapted_sha256"])
        generated = importer.with_strict_rotary_cache(layout)
        self.assertIn(b"bool snapshot_table = true", generated)
        self.assertIn(b"cos_sin_cache_data_ = nullptr;", generated)
        with self.assertRaisesRegex(ValueError, "descriptor layout differs"):
            importer.cann82_rotary_layout(layout)

    def test_cann82_optional_providers_require_locked_inputs(self):
        recipe = json.loads((PACKAGE / "native-inputs.json").read_text())
        relative = recipe["cann82_paged_kv"]["source"]
        original = (FIXED_SOURCE / relative).read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Exercise the standalone KV option without a local CANN install.
            opapi = root / "libopapi.so"
            opapi.write_bytes(b"test opapi bytes")
            recipe["cann82_rope"]["opapi_sha256"] = hashlib.sha256(opapi.read_bytes()).hexdigest()
            recipe["files"] = {}
            (root / "native-inputs.json").write_text(json.dumps(recipe), encoding="utf-8")
            script = root / "import_native.py"
            script.write_bytes((PACKAGE / script.name).read_bytes())
            source = root / "fixed" / relative
            source.parent.mkdir(parents=True)
            source.write_bytes(original)
            command = [sys.executable, str(script), "--source", str(root / "fixed"),
                       "--output", str(root / "generated"), "--cann82-paged-kv",
                       "--cann82-opapi", str(opapi)]
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            generated = root / "generated/reshape_and_cache_flash_ascendc.cpp"
            self.assertEqual(generated.read_bytes(), original)
            source.write_bytes(original + b"\n// changed\n")
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend paged KV kernel mismatch", result.stderr)
            opapi.write_bytes(b"changed toolkit")
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend CANN 8.2 opapi mismatch", result.stderr)

            declaration = root / "aclnn_fused_infer_attention_score_v3.h"
            declaration.write_bytes(b"test V3 header")
            recipe["cann82_varlen_bsh"]["header_sha256"] = hashlib.sha256(
                declaration.read_bytes()).hexdigest()
            (root / "native-inputs.json").write_text(json.dumps(recipe), encoding="utf-8")
            opapi.write_bytes(b"test opapi bytes")
            varlen = command[:6] + ["--cann82-varlen-header", str(declaration),
                                    "--cann82-opapi", str(opapi)]
            result = subprocess.run(varlen, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            generated = root / "generated/aclnnop" / declaration.name
            self.assertEqual(generated.read_bytes(), declaration.read_bytes())
            declaration.write_bytes(b"changed V3 header")
            result = subprocess.run(varlen, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"pinned Ascend V3 attention declaration mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
