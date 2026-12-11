import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from conformance.sources import manifest_digest, sha256_file, tree_manifest


SPEC = importlib.util.spec_from_file_location(
    "run_small_lm", Path(__file__).resolve().parents[1] / "tools/run_small_lm.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SmallRunTests(unittest.TestCase):
    def test_eagle_target_is_nested_frozen_real_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            child = root / "target-model"
            child.mkdir()
            (child / "fixture-schema.json").write_text(json.dumps({"family": "minicpm4_mup"}))
            (child / "model.safetensors").write_bytes(b"actual checkpoint input")
            files = tree_manifest(child)
            (child / "fixture.lock.json").write_text(json.dumps({
                "files": files, "manifest_sha256": manifest_digest(files)
            }))
            schema = {"family": "minicpm_eagle_target", "target_fixture": {
                "directory": "target-model", "family": "minicpm4_mup",
                "lock_sha256": sha256_file(child / "fixture.lock.json")
            }}
            self.assertEqual(MODULE.target_fixture(root, schema)[0], child)
            schema["target_fixture"]["directory"] = "../other"
            with self.assertRaisesRegex(ValueError, "frozen"):
                MODULE.target_fixture(root, schema)
            schema["target_fixture"]["directory"] = "target-model"
            (child / "model.safetensors").write_bytes(b"modified checkpoint")
            with self.assertRaisesRegex(ValueError, "modified"):
                MODULE.target_fixture(root, schema)

    def test_paged_dense_does_not_fabricate_recurrent_state(self):
        for family in ("qwen3_paged", "qwen3_flash"):
            state = MODULE.state_arguments(family, 6, 1)
            self.assertEqual(set(state), {"block_tables", "slot_mapping"})
            self.assertEqual(state["slot_mapping"], ([6], "int64"))
            with self.assertRaises(ValueError):
                MODULE.state_arguments(family, 255, 2)

    def test_visual_fixture_requires_real_input_not_text_only_alias(self):
        for family in ("minicpmv_pixels", "qwen3_vl_text"):
            with self.assertRaises(ValueError):
                MODULE.validate_media({"family": family, "media_input": {}})
        self.assertIsNone(MODULE.validate_media({"family": "qwen3_vl_text"}))
        media = MODULE.media_specification("minicpmv_pixels")
        media.update(sha256="digest", raw_sha256="digest")
        self.assertEqual(
            MODULE.validate_media({"family": "minicpmv_pixels", "media_input": media}),
            media,
        )

    def test_modified_python_and_added_file_fail_full_wheel_identity(self):
        for mutation in ("python", "extra", "archive", "failed_build"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                wheel_root = root / "wheel-extracted"
                wheel_root.mkdir()
                (wheel_root / "libinfiniops.so").write_bytes(b"native")
                (wheel_root / "loader.py").write_bytes(b"original loader")
                (root / "dist").mkdir()
                archive = root / "dist/model.whl"
                with zipfile.ZipFile(archive, "w") as wheel:
                    for path in wheel_root.iterdir():
                        wheel.write(path, path.name)
                report = {
                    "status": "BUILT_AND_IMPORTED",
                    "lm_built": True,
                    "wheel": {
                        "filename": archive.name,
                        "wheel_sha256": sha256_file(archive),
                        "native_files": {
                            "libinfiniops.so": sha256_file(
                                wheel_root / "libinfiniops.so"
                            )
                        },
                    },
                }
                record = root / "report.json"
                record.write_text(json.dumps(report))
                MODULE.verify_wheel(wheel_root, record)
                if mutation == "python":
                    (wheel_root / "loader.py").write_bytes(b"patched loader")
                elif mutation == "extra":
                    (wheel_root / "extra.py").write_bytes(b"unexpected")
                elif mutation == "archive":
                    with archive.open("ab") as stream:
                        stream.write(b"changed")
                else:
                    report["status"] = "FAILED"
                    record.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    MODULE.verify_wheel(wheel_root, record)

    def test_checkpoint_add_remove_and_change_are_rejected(self):
        for mutation in ("change", "add", "remove"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                (root / "config.json").write_text("{}")
                (root / "model.safetensors").write_bytes(b"checkpoint")
                files = tree_manifest(root)
                (root / "fixture.lock.json").write_text(
                    json.dumps(
                        {"files": files, "manifest_sha256": manifest_digest(files)}
                    )
                )
                MODULE.verify_fixture(root)
                if mutation == "change":
                    (root / "model.safetensors").write_bytes(b"changed")
                elif mutation == "add":
                    (root / "extra.safetensors").write_bytes(b"extra")
                else:
                    (root / "config.json").unlink()
                with self.assertRaisesRegex(ValueError, "modified"):
                    MODULE.verify_fixture(root)

    def test_unexpected_and_missing_native_keys_cannot_be_silently_unchecked(self):
        schema = {
            "expected_native_weights": {"raw": {}},
            "derived_weights": {"alias": {}},
        }
        MODULE.validate_native_keys({"raw": 1, "alias": 2}, schema)
        for keys in ({"raw": 1}, {"raw": 1, "alias": 2, "uninitialized": 3}):
            with self.assertRaisesRegex(ValueError, "keys"):
                MODULE.validate_native_keys(keys, schema)
        schema["derived_weights"]["raw"] = {}
        with self.assertRaisesRegex(ValueError, "keys"):
            MODULE.validate_native_keys({"raw": 1, "alias": 2}, schema)

    def test_gated_delta_routes_zero_initial_row_then_its_own_state(self):
        prefill = MODULE.state_arguments("gated_delta", 0, 6)
        decode = MODULE.state_arguments("gated_delta", 6, 1)
        self.assertEqual(prefill["mamba_init_state_indices"], ([0], "int32"))
        self.assertEqual(prefill["mamba_final_state_indices"], ([1], "int32"))
        self.assertEqual(decode["mamba_init_state_indices"], ([1], "int32"))
        self.assertEqual(decode["slot_mapping"], ([6], "int64"))
        self.assertEqual(MODULE.state_arguments("mamba", 0, 6), {})
        with self.assertRaisesRegex(ValueError, "block"):
            MODULE.state_arguments("gated_delta", 256, 1)


if __name__ == "__main__":
    unittest.main()
