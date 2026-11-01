import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "assemble_candidate_sdk",
    Path(__file__).resolve().parents[1] / "tools/assemble_candidate_sdk.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CandidateSdkTests(unittest.TestCase):
    def test_default_prefix_is_preserved_and_new_prefix_does_not_touch_old_sdk(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            build, legacy, output = (
                root / "r1/build",
                root / "legacy/sdk",
                root / "evidence",
            )
            build.mkdir(parents=True)
            legacy.mkdir(parents=True)
            paths = MODULE.assembly_destinations(build, legacy, output)
            self.assertEqual(paths[2], (root / "r1/sdk").resolve())
            old_sdk = root / "r1/sdk"
            old_sdk.mkdir()
            (old_sdk / "sentinel").write_bytes(b"frozen r1")
            prefix = root / "r2/sdk"
            paths = MODULE.assembly_destinations(build, legacy, output, prefix)
            self.assertEqual(paths[2], prefix.resolve())
            self.assertFalse(prefix.exists())
            self.assertFalse(output.exists())
            self.assertEqual((old_sdk / "sentinel").read_bytes(), b"frozen r1")

    def test_even_empty_existing_destination_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            build, legacy, output, prefix = (
                root / "build",
                root / "legacy",
                root / "evidence",
                root / "new-sdk",
            )
            prefix.mkdir()
            with self.assertRaisesRegex(ValueError, "new paths"):
                MODULE.assembly_destinations(build, legacy, output, prefix)
            other_prefix = root / "other-sdk"
            output.mkdir()
            with self.assertRaisesRegex(ValueError, "new paths"):
                MODULE.assembly_destinations(build, legacy, output, other_prefix)

    def test_prefix_and_evidence_must_not_overlap_inputs_or_each_other(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            build, legacy = root / "build", root / "legacy"
            pairs = [
                (build / "sdk", root / "evidence"),
                (legacy / "sdk", root / "evidence"),
                (root / "sdk", root / "sdk/evidence"),
                (root / "evidence/sdk", root / "evidence"),
                (root / "same", root / "same"),
                (root / "sdk", build / "evidence"),
                (root / "sdk", legacy / "evidence"),
                (root / "unused/../legacy/sdk", root / "evidence"),
            ]
            for prefix, output in pairs:
                with self.subTest(prefix=str(prefix), output=str(output)):
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        MODULE.assembly_destinations(build, legacy, output, prefix)

    def test_runtime_manifest_cannot_smuggle_legacy_ops(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.assertEqual(
                MODULE.component_relative(
                    "InfiniRT", root / "lib/libinfinirt.so", root
                ),
                "lib/libinfinirt.so",
            )
            for component in ("InfiniRT", "InfiniCCL"):
                for relative in (
                    "lib/libinfiniops.so",
                    "include/infini/ops.h",
                    "include/base/add.h",
                ):
                    with self.assertRaisesRegex(ValueError, "Non-component"):
                        MODULE.component_relative(component, root / relative, root)
            with self.assertRaisesRegex(ValueError, "escaped"):
                MODULE.component_relative(
                    "InfiniRT", root.parent / "other/libinfinirt.so", root
                )

    def test_elf_absolute_needed_and_old_ops_rejected(self):
        for needed in ("/tmp/sampling.so", "libinfiniops.so", "libinfiniops_legacy.so"):
            with self.assertRaises(ValueError):
                MODULE.audit_needed("(NEEDED) Shared library: [" + needed + "]")
        with self.assertRaises(ValueError):
            MODULE.audit_needed("(NEEDED) [libinfinirt.so]\n(RUNPATH) [/old/sdk/lib]")
        self.assertEqual(
            MODULE.audit_needed("(NEEDED) [sampling.so]\n(RUNPATH) [$ORIGIN]"),
            ["sampling.so"],
        )


if __name__ == "__main__":
    unittest.main()
