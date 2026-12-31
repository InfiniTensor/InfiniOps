"""Exercise provider generation without installed vendor SDKs or compilers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "generate_providers.py"
ADAPTER = '''\
def catalog():
    return ["math/sin", "math/cos", "math/tan"]

def generate(ctx):
    header = ctx.sdk / "features.h"
    ctx.watch(header)
    features = header.read_text().split()
    ctx.metadata["features"] = sorted(features)
    for key in catalog():
        if not ctx.selected(key):
            continue
        op = key.split("/")[1]
        if op not in features:
            ctx.skip(key, "missing SDK overload")
            continue
        suffix = ".cu" if op == "sin" else ".cc"
        ctx.emit(op + suffix, f"// v1\\nINFINIOPS_IMPLEMENTATION(GROUP, Group_{op})\\n", [key])
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProviderGeneration(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve() / "package with spaces"
        self.sdk = self.root / "sdk"
        self.sdk.mkdir(parents=True)
        self.header = self.sdk / "features.h"
        self.header.write_text("sin cos")
        self.adapter = self.root / "provider_adapter.py"
        self.adapter.write_text(ADAPTER)
        self.contracts = self.root / "contracts"
        (self.contracts / "math").mkdir(parents=True)
        for op in ("cos", "sin", "tan"):
            (self.contracts / "math" / (op + ".json")).write_text("{}")
        self.out = self.root / "generated"

    def generate(self, *args, error=None):
        result = subprocess.run(
            [sys.executable, "-B", str(TOOL), "--contracts", str(self.contracts),
             "--device", "cpu", "--adapter", str(self.adapter), "--sdk", str(self.sdk),
             "--output", str(self.out), *args],
            capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads((self.out / "manifest.json").read_text())

    def snapshot(self):
        return {p.name: (digest(p), p.stat().st_mtime_ns) for p in self.out.iterdir()}

    def test_catalog_decisions_and_dependencies(self):
        manifest = self.generate()
        self.assertEqual(manifest["device"], "cpu")
        self.assertEqual(manifest["metadata"]["features"], ["cos", "sin"])
        self.assertEqual(manifest["adapter_sha256"], digest(self.adapter))
        self.assertEqual(manifest["skipped"], {"math/tan": "missing SDK overload"})
        self.assertEqual(manifest["generated"], [
            dict(source="cos.cc", contracts=["math/cos"], sha256=digest(self.out / "cos.cc")),
            dict(source="sin.cu", contracts=["math/sin"], sha256=digest(self.out / "sin.cu")),
        ])
        self.assertEqual((self.out / "sources.txt").read_text(), "cos.cc\nsin.cu\n")
        self.assertEqual((self.out / "contracts.txt").read_text(), "math/cos\nmath/sin\n")
        deps = (self.out / "dependencies.txt").read_text().splitlines()
        self.assertEqual(deps, sorted(set(deps)))
        self.assertTrue({self.header, *self.contracts.rglob("*.json")} <= set(map(Path, deps)))

    def test_multiple_mappings_in_one_source(self):
        self.adapter.write_text(ADAPTER.split("def generate")[0] + """
def generate(ctx):
    ctx.emit("pair.cc", "INFINIOPS_IMPLEMENTATION(GROUP, Pair)", ["math/sin", "math/cos"])
    ctx.skip("math/tan", "missing SDK overload")
""")
        manifest = self.generate()
        self.assertEqual(manifest["generated"], [
            dict(source="pair.cc", contracts=["math/cos", "math/sin"],
                 sha256=digest(self.out / "pair.cc")),
        ])
        self.generate("--exclude", "math/sin", error="invalid generated source")

    def test_selection_and_unavailable_required_mapping(self):
        manifest = self.generate("--only", "math/sin")
        self.assertEqual(set(manifest["skipped"]), {"math/tan", "math/cos"})
        self.assertEqual((self.out / "sources.txt").read_text(), "sin.cu\n")
        before = self.snapshot()
        self.generate("--only", "math/tan", error="requested provider unavailable")
        self.generate("--only", "math/sin", "--exclude", "math/sin", error="conflicting")
        self.generate("--exclude", "math/unknown", error="unknown")
        self.assertEqual(self.snapshot(), before)

    def test_repeatability_adapter_fix_and_sdk_change(self):
        self.generate()
        # Ensure a rewrite of identical bytes is detected even on coarse filesystems.
        for p in self.out.iterdir():
            os.utime(p, (1000000000, 1000000000))
        original = self.snapshot()
        self.generate()
        self.assertEqual(self.snapshot(), original)
        self.adapter.write_text(ADAPTER.replace("// v1", "// v2"))
        updated = self.generate()
        self.assertEqual(updated["adapter_sha256"], digest(self.adapter))
        for entry in updated["generated"]:
            path = self.out / entry["source"]
            self.assertIn("// v2", path.read_text())
            self.assertNotEqual(entry["sha256"], original[path.name][0])
            self.assertEqual(entry["sha256"], digest(path))
        self.assertEqual(original["sources.txt"], self.snapshot()["sources.txt"])
        before = self.snapshot()
        self.header.write_text("tan sin")
        self.generate()
        self.assertFalse((self.out / "cos.cc").exists())
        self.assertTrue((self.out / "tan.cc").exists())
        self.assertEqual(before["sin.cu"], self.snapshot()["sin.cu"])
        empty = self.generate("--exclude", "math/sin", "--exclude", "math/tan")
        self.assertEqual(empty["generated"], [])
        self.assertEqual(len(empty["skipped"]), 3)
        for name in ("sources.txt", "contracts.txt"):
            self.assertEqual((self.out / name).read_bytes(), b"")
        self.assertFalse((self.out / "sin.cu").exists())
        self.assertFalse((self.out / "tan.cc").exists())

    def test_registration_ownership_and_order(self):
        self.generate()
        manual = self.out / "manual.cc"
        manual.write_text("INFINIOPS_IMPLEMENTATION(PRIMARY, Primary)")
        self.generate("--only", "math/cos")
        self.assertTrue(manual.is_file())
        self.adapter.write_text(ADAPTER.replace("Group_{op}", "Same"))
        self.generate(error="duplicate registration anchor")
        sys.path.insert(0, str(TOOL.parent))
        try:
            from assemble_providers import assemble
        finally:
            sys.path.pop(0)
        group = self.out / "cos.cc"
        dest = self.root / "assembly.cc"
        assemble([group, manual], dest, leaves={manual: ("key", "sha", "kCpu")},
                 leaf_anchors=[(manual, "leaf_primary")], generated=[group])
        calls = dest.read_text()
        self.assertLess(calls.index("register_leaf_primary(registry,"),
                        calls.index("register_Group_cos(registry);"))
        with self.assertRaisesRegex(ValueError, "absent"):
            assemble([group], dest, generated=[manual])
        with self.assertRaisesRegex(ValueError, "GROUP"):
            assemble([manual], dest, generated=[manual])

    def test_invalid_catalog_and_missing_inputs(self):
        for keys, message in [
            ([], "empty"), (["math/sin", "math/sin"], "duplicate"),
            (["math/../sin"], "invalid provider contract path"),
            (["math/unknown"], "missing generation input"),
        ]:
            with self.subTest(keys=keys):
                self.adapter.write_text(f"def catalog(): return {keys!r}\ndef generate(ctx): pass\n")
                self.generate(error=message)
        self.adapter.write_text(ADAPTER)
        self.header.unlink()
        self.generate(error="missing generation input")

    def test_missing_duplicate_or_invalid_decisions(self):
        for stmt, error in [
            ("pass", "missing provider decisions"),
            ("ctx.selected('math/unknown')", "undeclared provider contract"),
            ("ctx.skip('math/sin', '  ')", "invalid skip"),
            ("ctx.skip('math/sin', None)", "invalid skip"),
            ("ctx.skip('math/sin', 'no'); ctx.skip('math/sin', 'no')", "invalid skip"),
            ("ctx.emit('../escape.cc', 'x', ['math/sin'])", "invalid generated source"),
            ("ctx.emit('unit.cc', 'x', ['math/sin'] * 2)", "invalid generated source"),
            ("ctx.emit('unit.cc', 'x', ['math/unknown'])", "invalid generated source"),
            ("ctx.emit('unit.cc', 'x', ['math/sin']); ctx.emit('unit.cc', 'y', ['math/cos'])",
             "invalid generated source"),
            ("ctx.emit('a.cc', 'x', ['math/sin']); ctx.emit('b.cc', 'y', ['math/sin'])",
             "duplicate mapping"),
            ("ctx.skip('math/sin', 'no'); ctx.emit('a.cc', 'x', ['math/sin'])", "duplicate mapping"),
        ]:
            with self.subTest(stmt=stmt):
                self.adapter.write_text(ADAPTER.split("def generate")[0] + "def generate(ctx): " + stmt + "\n")
                self.generate(error=error)
                self.assertFalse(self.out.exists())

    def test_adapter_error_preserves_previous_output(self):
        self.generate()
        before = self.snapshot()
        self.adapter.write_text(ADAPTER.replace("// v1", "// v2") +
                                '    raise RuntimeError("failed to resolve SDK")\n')
        self.generate(error="failed to resolve SDK")
        self.assertEqual(self.snapshot(), before)

    def test_bad_second_registration_preserves_previous_output(self):
        self.generate()
        before = self.snapshot()
        # The first unit also changes. No part of that update may reach the build.
        self.adapter.write_text(ADAPTER.replace("// v1", "// v2").replace(
            "GROUP", "{'PRIMARY' if op == 'sin' else 'GROUP'}"))
        self.generate(error="GROUP")
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
