import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


IMPORTER = Path(__file__).resolve().parents[3] / "legacy/providers/hygon/prepare_source.py"
KERNEL = "native/cuda/hygon/ops/copy/kernel.h"
HELPER = "native/cuda/ops/copy/kernel.cuh"


class SourceImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = root / "fixed"
        self.output = root / "generated"
        self.provider = root / "copy.cc"
        self.lock = root / "lock.json"
        entries = {
            KERNEL: f'#include "{HELPER}"\n#include "base/copy.h"\n',
            HELPER: "// fixed device kernel\n",
        }
        files = {}
        for name, text in entries.items():
            path = self.source / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = text.encode("utf-8")
            path.write_bytes(data)
            files["src/" + name] = hashlib.sha256(data).hexdigest()
        self.provider.write_text(f'#include "{KERNEL}"\n', encoding="utf-8")
        self.lock.write_text(json.dumps({"projects": {"InfiniOps": {
            "revision": "fixture", "files": files,
        }}}), encoding="utf-8")

    def import_sources(self, *options):
        return subprocess.run([
            sys.executable, "-B", str(IMPORTER), "--source", str(self.source),
            "--lock", str(self.lock), "--output", str(self.output),
            "--providers", str(self.provider), *options,
        ], text=True, capture_output=True, check=False)

    def test_provider_include_drives_transitive_closure_and_reconfigure(self):
        for _ in range(2):
            result = self.import_sources()
            self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / "source-audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report["implementation_headers"], [KERNEL])
        self.assertEqual(set(report["source_files"]), {KERNEL, HELPER})
        self.assertEqual(report["provided_by_compatibility_sdk"], ["base/copy.h"])
        expected = {(self.source / "src" / name).resolve() for name in (KERNEL, HELPER)}
        lines = (self.output / "source-dependencies.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(set(map(Path, lines)), expected)

    def test_changed_transitive_source_fails_before_import(self):
        (self.source / "src" / HELPER).write_text("modified", encoding="utf-8")
        result = self.import_sources()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fixed source hash mismatch", result.stderr)
        self.assertFalse(self.output.exists())

    def test_legacy_import_excludes_the_standalone_argmax_kernel(self):
        relative = "native/cuda/nvidia/ops/argmax/kernel.cuh"
        kernel = self.source / "src" / relative
        kernel.parent.mkdir(parents=True)
        data = b"// platform-neutral block reduction\n"
        kernel.write_bytes(data)
        lock = json.loads(self.lock.read_text(encoding="utf-8"))
        lock["projects"]["InfiniOps"]["files"][f"src/{relative}"] = hashlib.sha256(
            data
        ).hexdigest()
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        self.provider.write_text(
            f'#include "{KERNEL}"\n#include "{relative}"\n'
            '#include "native/cuda/nvidia/runtime_.h"\n',
            encoding="utf-8",
        )

        result = self.import_sources()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / "source-audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report["implementation_headers"], [KERNEL])
        self.assertEqual(set(report["source_files"]), {KERNEL, HELPER})
        self.assertFalse((self.output / relative).exists())

    def test_linked_attention_import_uses_sdk_headers_and_frozen_sources(self):
        wrapper = "linked/torch/hygon/ops/flash_attn_varlen_func/flash_attn.cc"
        helper = "linked/torch/ops/flash_attn_varlen_func.h"
        entries = {
            wrapper: f'#include "{helper}"\n#include "torch/hygon/c10.h"\n',
            helper: '#include "base/flash_attn_varlen_func.h"\n#include "tensor.h"\n',
            "torch/hygon/c10.h": '#include "device.h"\n',
        }
        lock = json.loads(self.lock.read_text(encoding="utf-8"))
        for name, source in entries.items():
            path = self.source / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.encode("utf-8"))
            lock["projects"]["InfiniOps"]["files"][f"src/{name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        self.provider.write_text(f'#include "{wrapper}"\n#include "{KERNEL}"\n',
                                 encoding="utf-8")

        result = self.import_sources("--linked-attention")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / "source-audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report["implementation_headers"], [wrapper])
        self.assertEqual(set(report["source_files"]), set(entries))
        self.assertEqual(report["provided_by_compatibility_sdk"],
                         ["base/flash_attn_varlen_func.h", "device.h", "tensor.h"])
        (self.source / "src" / helper).write_text("modified", encoding="utf-8")
        result = self.import_sources("--linked-attention")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fixed source hash mismatch", result.stderr)
        self.assertEqual((self.output / helper).read_bytes(), entries[helper].encode("utf-8"))

    def test_aten_keeps_only_hygon_instantiation_and_pins_both_source_and_output(self):
        relative = "torch/ops/add/add.cc"
        guard = "torch/hygon/c10.h"
        instances = ("Cpu", "Nvidia", "Cambricon", "Ascend", "Metax", "Moore",
                     "Iluvatar", "Hygon", "Mars")
        prefix = '#include "base/add.h"\nvoid implementation_body() {}\n'
        data = prefix + "".join(
            f"template class Operator<Add, Device::Type::k{device}, 1>;\n"
            for device in instances
        )
        lock = json.loads(self.lock.read_text(encoding="utf-8"))
        for name, source in ((relative, data), (guard, '#include "device.h"\n')):
            path = self.source / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.encode("utf-8"))
            lock["projects"]["InfiniOps"]["files"][f"src/{name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        self.provider.write_text(f'#include "{relative}"\n#include "{guard}"\n',
                                 encoding="utf-8")
        result = self.import_sources("--aten-alternates")
        self.assertEqual(result.returncode, 0, result.stderr)
        filtered = (prefix + "template class Operator<Add, Device::Type::kHygon, 1>;\n").encode(
            "utf-8"
        )
        self.assertEqual((self.output / relative).read_bytes(), filtered)
        report = json.loads((self.output / "source-audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report["provided_by_compatibility_sdk"], ["base/add.h", "device.h"])
        self.assertEqual(report["source_files"][relative], hashlib.sha256(data.encode()).hexdigest())
        self.assertEqual(report["hygon_aten_materialized_files"][relative],
                         hashlib.sha256(filtered).hexdigest())
        (self.output / relative).write_text("modified", encoding="utf-8")
        result = self.import_sources("--aten-alternates")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output pollution", result.stderr)


if __name__ == "__main__":
    unittest.main()
