import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from conformance.sources import manifest_digest, sha256_file, tree_manifest


TOOL = Path(__file__).resolve().parents[1] / "tools/check_restored_lm_runtime.py"
SPEC = importlib.util.spec_from_file_location("runtime_check", TOOL)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class RuntimeRecoveryTest(unittest.TestCase):
    def test_relocated_runtime_must_match_payload_but_may_regenerate_pip_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            site = root / "site"
            pkg = site / "model_runtime"
            pkg.mkdir(parents=True)
            native = pkg / "kernels.so"
            native.write_bytes(b"frozen-kernel")
            metadata = site / "runtime-1.0.dist-info"
            metadata.mkdir()
            installer = metadata / "INSTALLER"
            installer.write_text("initial installer")

            interpreter = Path(sys.executable).resolve(strict=True)

            def record(path):
                files = tree_manifest(site)
                path.write_text(json.dumps({
                    "site": str(site), "files": files,
                    "manifest_sha256": manifest_digest(files),
                    "python": str(interpreter), "python_sha256": sha256_file(interpreter),
                    "packages": [{"name": "runtime", "version": "1.0"}],
                }), encoding="utf-8")

            original = root / "original.lock.json"
            record(original)
            with self.assertRaisesRegex(ValueError, "Original runtime lock hash differs"):
                CHECK.freeze(original, "0" * 64)
            summary = root / "summary.json"
            summary.write_text(json.dumps(CHECK.freeze(original, sha256_file(original))), encoding="utf-8")
            self.assertNotIn("kernels.so", summary.read_text())

            restored = root / "restored.lock.json"
            installer.write_text("restored installer")
            record(restored)
            self.assertTrue(CHECK.verify(summary, restored)["payload_matches"])
            native.write_bytes(b"changed-kernel")
            with self.assertRaisesRegex(ValueError, "Restored runtime directory"):
                CHECK.verify(summary, restored)
            record(restored)
            self.assertFalse(CHECK.verify(summary, restored)["payload_matches"])
