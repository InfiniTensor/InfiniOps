import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    tools = ROOT / ("legacy/tools" if name == "generate_native_registration" else "tools")
    spec = importlib.util.spec_from_file_location(name, tools / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class NativeMigrationTests(unittest.TestCase):
    def fixture(self, root):
        verifier = module("verify_native_inputs")
        native, public = root / "native", root / "public"
        (native / "src").mkdir(parents=True)
        (public / "src/base").mkdir(parents=True)
        data = b"// fixed source\n"
        digest = hashlib.sha256(data).hexdigest()
        (native / "src/kernel.h").write_bytes(data)
        declaration = b"class Op : public Operator<Op> {};\n"
        (public / "src/base/op.h").write_bytes(declaration)
        provider_path = "src/native/cpu/ops/op/kernel.h"
        provider = b"class Operator<Op, Device::Type::kCpu, 0> {};\n"
        path = native / provider_path
        path.parent.mkdir(parents=True)
        path.write_bytes(provider)
        put(native / verifier.PROFILE, {"op": {"implementations": [0]}})
        records = {"src/kernel.h": digest, "src/base/op.h": hashlib.sha256(declaration).hexdigest(),
                   "src/operator.h": digest, provider_path: hashlib.sha256(provider).hexdigest(),
                   verifier.PROFILE: verifier.sha(native / verifier.PROFILE)}
        put(root / "lock.json", {"projects": {"InfiniOps": {
            "revision": verifier.REVISION, "files": records}}})
        manifest = {"revision": verifier.REVISION, "old_dispatch_imported": False,
                    "profile": verifier.PROFILE,
                    "providers": [{"operator": "op", "cpp_name": "Op", "device": "cpu", "slot": 0,
                                   "header": "native/cpu/ops/op/kernel.h"}],
                    "capabilities": [{"operator": "op", "public_api_only": False, "devices": ["cpu"]}],
                    "files": [{"source": p, "destination": p, "sha256": records[p]}
                              for p in ("src/kernel.h", provider_path, verifier.PROFILE)]}
        put(native / "source-manifest.json", manifest)
        put(public / "public-inputs.json", {"revision": verifier.REVISION,
                                            "files": {"src/base/op.h": records["src/base/op.h"]}})
        return verifier, native, public, root / "lock.json", manifest

    def test_integrity_and_extra_old_dispatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            verifier, native, public, lock, _ = self.fixture(Path(directory))
            self.assertEqual(verifier.verify(native, public, lock)["status"], "VERIFIED")
            (native / "src/operator.h").write_text("old dispatcher")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                verifier.verify(native, public, lock)

    def test_changed_native_and_public_bytes_rejected(self):
        for scope, relative in (("native", "src/kernel.h"), ("public", "src/base/op.h")):
            with self.subTest(scope=scope), tempfile.TemporaryDirectory() as directory:
                verifier, native, public, lock, _ = self.fixture(Path(directory))
                ((native if scope == "native" else public) / relative).write_text("changed")
                with self.assertRaisesRegex(ValueError, "differs"):
                    verifier.verify(native, public, lock)

    def test_dispatch_cannot_be_declared_an_ordinary_source(self):
        with tempfile.TemporaryDirectory() as directory:
            verifier, native, public, lock, manifest = self.fixture(Path(directory))
            (native / "src/operator.h").write_bytes(b"// fixed source\n")
            manifest["files"].append({"source": "src/operator.h", "destination": "src/operator.h",
                                      "sha256": hashlib.sha256(b"// fixed source\n").hexdigest()})
            put(native / "source-manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "forbidden"):
                verifier.verify(native, public, lock)

    def test_path_escape_and_symlink_inputs_rejected(self):
        verifier = module("verify_native_inputs")
        with tempfile.TemporaryDirectory() as directory:
            for value in ("../outside.h", "/outside.h", "C:/outside.h", "src\\file.h"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    verifier.safe_file(Path(directory), value)

    def test_omitted_provider_and_changed_capabilities_rejected(self):
        for field, value in (("providers", []), ("capabilities", [])):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                verifier, native, public, lock, manifest = self.fixture(Path(directory))
                manifest[field] = value
                put(native / "source-manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "inventory|capabilities"):
                    verifier.verify(native, public, lock)

    def test_registration_platform_prelude_stale_cleanup_and_incremental(self):
        generator = module("generate_native_registration")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "generated"
            put(manifest, {"old_dispatch_imported": False, "providers": [
                {"operator": "fill", "cpp_name": "Fill", "device": "cpu", "slot": 0,
                 "header": "native/cpu/ops/fill/fill.h"},
                {"operator": "chunk_gated_delta_rule", "cpp_name": "ChunkGatedDeltaRule", "device": "nvidia", "slot": 0,
                 "header": "native/cuda/nvidia/ops/chunk_gated_delta_rule/kernel.h"}]})
            self.assertEqual(generator.generate(manifest, output, ["cpu", "nvidia"]), 2)
            gpu = output / "register_lm_native_nvidia_chunk_gated_delta_rule_0.cu"
            text = gpu.read_text()
            self.assertLess(text.index("nvidia/data_type_.h"), text.index("chunk_gated_delta_rule/kernel.h"))
            sentinel = output / "register_lm_native_cpu_fill_0.cu"
            self.assertTrue(sentinel.exists())
            self.assertFalse(sentinel.with_suffix(".cc").exists())
            os.utime(sentinel, ns=(1000000000, 1000000000))
            before = sentinel.stat().st_mtime_ns
            generator.generate(manifest, output, ["cpu", "nvidia"])
            self.assertEqual(before, sentinel.stat().st_mtime_ns)
            generator.generate(manifest, output, ["cpu"])
            self.assertFalse(gpu.exists())
            self.assertFalse(sentinel.exists())
            self.assertTrue(sentinel.with_suffix(".cc").exists())
            self.assertNotIn("nvidia", (output / "lm_native_registry.cc").read_text())

    def test_duplicate_registration_rejected(self):
        generator = module("generate_native_registration")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = {"operator": "fill", "cpp_name": "Fill", "device": "cpu", "slot": 0,
                     "header": "native/cpu/ops/fill/fill.h"}
            put(root / "manifest.json", {"old_dispatch_imported": False, "providers": [entry, entry]})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                generator.generate(root / "manifest.json", root / "out", ["cpu"])

    def test_private_replacement_preserves_route_and_checks_source(self):
        generator = module("generate_native_registration")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "native"
            compatibility = root / "legacy"
            source = native / "src/native/cpu/ops/fill/fill.h"
            source.parent.mkdir(parents=True)
            source.write_text("pinned input")
            replacement = compatibility / "adapters/fill/provider.h"
            replacement.parent.mkdir(parents=True)
            replacement.write_text("new typed implementation")
            route = {"operator": "fill", "cpp_name": "Fill", "device": "cpu", "slot": 0,
                     "header": "native/cpu/ops/fill/fill.h"}
            manifest = native / "manifest.json"
            put(manifest, {"old_dispatch_imported": False, "providers": [route]})
            item = {"operator": "fill", "device": "cpu", "slot": 0,
                    "pinned_header_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "header": "adapters/fill/provider.h", "concrete": "replacement::Fill"}
            put(compatibility / "adapters/fill/provider.json", {"version": 1, "overrides": [item]})
            generator.generate(manifest, root / "out", ["cpu"], compatibility_root=compatibility)
            text = (root / "out/register_lm_native_cpu_fill_0.cc").read_text()
            self.assertIn('"lm.native.cpu.fill.0"', text)
            self.assertIn("add<replacement::Fill>", text)
            self.assertIn('"adapters/fill/provider.h"', text)
            audit = json.loads((root / "out/provider-overrides-audit.json").read_text())
            self.assertEqual(audit["overrides"][0]["replacement_sha256"], hashlib.sha256(replacement.read_bytes()).hexdigest())
            source.write_text("unexpected upstream change")
            with self.assertRaisesRegex(ValueError, "differs from pinned source"):
                generator.generate(manifest, root / "out", ["cpu"], compatibility_root=compatibility)


if __name__ == "__main__":
    unittest.main()
