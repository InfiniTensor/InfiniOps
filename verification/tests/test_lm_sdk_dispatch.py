import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_lm_sdk_dispatch import baseline_query_exports, parse, read_runtime_lock, verify_runtime_mappings


class SdkDispatchTests(unittest.TestCase):
    def test_runtime_lock_checks_actual_versioned_family_path_and_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixed = root / "fixed/libgalaxyhip.so.5.2"
            other = root / "other/libgalaxyhip.so.6"
            for path in (fixed, other):
                path.parent.mkdir()
                path.write_bytes(b"original DTK runtime")
            digest = hashlib.sha256(fixed.read_bytes()).hexdigest()
            lock = read_runtime_lock(json.dumps({"libgalaxyhip.so": {
                "path": str(fixed), "sha256": digest,
            }}))
            row = f"runtime-map\t{fixed}\n"
            self.assertEqual(verify_runtime_mappings(row * 3, lock), lock)
            with self.assertRaisesRegex(ValueError, "Expected one mapped vendor library"):
                verify_runtime_mappings("", lock)
            with self.assertRaisesRegex(ValueError, "Expected one mapped vendor library"):
                verify_runtime_mappings(row + f"runtime-map\t{other}\n", lock)
            with self.assertRaisesRegex(ValueError, "differs from the frozen path"):
                verify_runtime_mappings(f"runtime-map\t{other}\n", lock)
            with self.assertRaisesRegex(ValueError, "differs from the frozen path"):
                verify_runtime_mappings(f"runtime-map\t{fixed} (deleted)\n", lock)
            fixed.write_bytes(b"modified runtime at the original path")
            with self.assertRaisesRegex(ValueError, "differs from the frozen SHA-256"):
                verify_runtime_mappings(row, lock)

    def test_baseline_export_coverage_matches_full_compiler_references(self):
        entries = [
            {"operator": "copy", "class_name": "Copy"},
            {"operator": "gemm", "class_name": "Gemm"},
        ]
        methods = ("active_implementation_indices", "DefaultConfig")

        def symbol(cls, device, method):
            return (
                f"infini::ops::Operator<infini::ops::{cls}, "
                f"(infini::rt::Device::Type){device}, 0ul>::"
                f"{method}(infini::rt::Device::Type)"
            )

        copy = [symbol("Copy", 10, method) for method in methods]
        gemm = [symbol("Gemm", 10, method) for method in methods]
        references = "\n".join(f"      U {name}" for name in [*copy, *gemm])
        exported = "\n".join([
            f"00000010 W {copy[0]}",
            f"00000020 T {copy[1]}@@INFINIOPS_1.0",
            f"00000030 T {symbol('Gemm', 6, methods[0])}",
            f"00000040 T {gemm[1]}@INFINIOPS_1.0",
            f"00000050 t {gemm[0]}",
        ])
        self.assertEqual(baseline_query_exports(references, exported, entries),
                         (entries[:1], {"gemm": gemm}))
        with self.assertRaisesRegex(ValueError, "Only one required query"):
            baseline_query_exports(references, exported + f"\n00000060 W {gemm[0]}", entries)
        with self.assertRaisesRegex(ValueError, "exports none"):
            baseline_query_exports(references, "", entries)
        with self.assertRaisesRegex(ValueError, "Missing verifier query reference"):
            baseline_query_exports(f"      U {copy[0]}", exported, entries)

    def test_shared_runtime_prefix_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ops, bundled_rt, separate_rt = (
                root / "ops/lib/libinfiniops.so", root / "ops/lib/libinfinirt.so",
                root / "rt/lib/libinfinirt.so",
            )
            for index, path in enumerate((ops, bundled_rt, separate_rt)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bytes([index]))
            row = "metax\tcopy\t0,\tavailable\t0\n"
            def output(rt):
                return row + f"mapped\t{ops}\nmapped\t{rt}\n"

            entries, devices = [{"operator": "copy"}], ["metax"]
            args = (entries, devices, root / "ops")
            result, libraries = parse(output(separate_rt) + "runtime-map\t/vendor/lib.so\n",
                                      *args, root / "rt")
            self.assertEqual(result, {"metax/copy": {"active": [0], "default": 0}})
            self.assertEqual(set(libraries), {str(ops.resolve()), str(separate_rt.resolve())})
            with self.assertRaisesRegex(ValueError, "mapped different SDK libraries"):
                parse(output(bundled_rt), *args, root / "rt")
            _, libraries = parse(output(bundled_rt), *args)
            self.assertEqual(set(libraries), {str(ops.resolve()), str(bundled_rt.resolve())})
