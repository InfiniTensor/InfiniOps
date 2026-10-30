"""Tests for the compile audit's evidence and input boundaries, not LM qualification."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "lm_integration", ROOT / "tools/lm_integration.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class LMIntegrationTests(unittest.TestCase):
    def test_probes_consume_symbols_and_real_submit_without_declaring_stubs(self):
        probes = MODULE.probe_sources(["Add", "Copy"], ["Config", "GemmConfig"])
        self.assertIn('"execution/submit.hpp"', probes["fixed_lm_add_submit"])
        self.assertIn(
            "execution::submit<infini::ops::Add>", probes["fixed_lm_add_submit"]
        )
        for name in ("Add", "Copy", "Config", "GemmConfig"):
            self.assertIn("= infini::ops::" + name + ";", probes["required_lm_symbols"])
        self.assertNotIn("namespace infini::ops", probes["required_lm_symbols"])
        with self.assertRaises(ValueError):
            MODULE.probe_sources(["Add; injected"], [])

    def test_failed_compile_and_timeout_never_become_compile_compatible(self):
        passed = {"exit_code": 0, "timed_out": False}
        self.assertEqual(MODULE._classification([passed] * 3), "COMPILE_COMPATIBLE")
        self.assertEqual(
            MODULE._classification(
                [passed, passed, {"exit_code": 1, "timed_out": False}]
            ),
            "NOT_COMPATIBLE",
        )
        self.assertEqual(
            MODULE._classification(
                [passed, passed, {"exit_code": 0, "timed_out": True}]
            ),
            "ERROR",
        )
        self.assertEqual(MODULE._classification([]), "ERROR")

    def test_compiler_suggestions_are_not_reported_as_missing_symbols(self):
        diagnostic = "error: 'GemmConfig' in namespace 'infini::ops' does not name a type; did you mean 'Config'?\n"
        diagnostic += "error: 'Copy' is not a member of 'infini::ops'\n"
        self.assertEqual(
            MODULE.missing_symbols(diagnostic, ["Copy", "GemmConfig", "Config"]),
            ["Copy", "GemmConfig"],
        )

    def test_real_child_exit_and_diagnostic_logs_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [
                sys.executable,
                "-c",
                "import sys; print('out'); print('missing symbol',file=sys.stderr); sys.exit(7)",
            ]
            result = MODULE.run_command(
                command, cwd=root, log_prefix=root / "test", timeout=10
            )
            self.assertEqual(result["exit_code"], 7)
            self.assertFalse(result["timed_out"])
            self.assertIn("missing symbol", Path(result["stderr"]).read_text())
            self.assertEqual(len(result["stderr_sha256"]), 64)

    def test_existing_or_overlapping_output_is_rejected_without_touching_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(
                **{
                    name: root / name
                    for name in (
                        "sources",
                        "source_lock",
                        "deps",
                        "deps_lock",
                        "ops_prefix",
                        "rt_prefix",
                    )
                }
            )
            args.output_root = root
            with self.assertRaisesRegex(ValueError, "new directory"):
                MODULE.audit(args)
            args.output_root = args.sources / "pollution"
            with self.assertRaisesRegex(ValueError, "overlap"):
                MODULE.audit(args)
            self.assertEqual(list(root.iterdir()), [])

    def test_development_include_folder_is_not_an_installed_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "include/infini").mkdir(parents=True)
            (root / "include/infini/ops.h").write_text("// test header\n")
            with self.assertRaisesRegex(ValueError, "installed CMake package"):
                MODULE._installed_manifest(root, "InfiniOps", ["include/infini/ops.h"])

    def test_headers_and_package_config_without_dynamic_library_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "include/infini").mkdir(parents=True)
            (root / "include/infini/ops.h").write_text("// header\n")
            config = root / "lib/cmake/InfiniOps/InfiniOpsConfig.cmake"
            config.parent.mkdir(parents=True)
            config.write_text("# package\n")
            with self.assertRaisesRegex(ValueError, "dynamic library"):
                MODULE._installed_manifest(root, "InfiniOps", ["include/infini/ops.h"])
            (root / "lib/libinfiniops.so").write_text("not a binary")
            with self.assertRaisesRegex(ValueError, "binary format"):
                MODULE._installed_manifest(root, "InfiniOps", ["include/infini/ops.h"])

    def test_fake_success_compiler_and_failed_negative_control_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stdout, stderr = root / "stdout", root / "stderr"
            stdout.write_text("true 1.0\n")
            stderr.write_text("")
            evidence = {
                "exit_code": 0,
                "timed_out": False,
                "stdout": str(stdout),
                "stderr": str(stderr),
            }
            with self.assertRaisesRegex(RuntimeError, "GNU GCC"):
                MODULE.validate_compiler_version(evidence)
            stdout.write_text("g++ (GCC) 13.3.0\nCopyright Free Software Foundation\n")
            MODULE.validate_compiler_version(evidence)
            # Even a fake success executable that prints a GCC banner cannot pass.
            with self.assertRaisesRegex(RuntimeError, "negative-control"):
                MODULE.validate_negative_control(evidence)
            evidence["exit_code"] = 1
            stderr.write_text("error: " + MODULE.NEGATIVE_MARKER)
            MODULE.validate_negative_control(evidence)
            evidence["timed_out"] = True
            with self.assertRaisesRegex(RuntimeError, "negative-control"):
                MODULE.validate_negative_control(evidence)


if __name__ == "__main__":
    unittest.main()
