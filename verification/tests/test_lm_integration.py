"""Tests for the compile audit's evidence and input boundaries, not LM qualification."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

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

    def test_failed_compile_dependency_block_and_timeout_are_distinct(self):
        passed = {"exit_code": 0, "timed_out": False}
        failed = {"exit_code": 1, "timed_out": False}
        blocked = "fatal error: pybind11/pybind11.h: No such file or directory\n"
        self.assertEqual(MODULE.compilation_outcome(passed, "", []), "PASS")
        self.assertEqual(
            MODULE.compilation_outcome(failed, blocked, []), "DEPENDENCY_BLOCKED"
        )
        for diagnostic in (
            "error: invalid expression",
            "fatal error: infini/ops/copy.h: No such file or directory",
            blocked + "error: 'Copy' is not a member of 'infini::ops'",
        ):
            self.assertEqual(
                MODULE.compilation_outcome(failed, diagnostic, ["Copy"]),
                "COMPILE_FAILED",
            )
        self.assertEqual(
            MODULE.compilation_outcome({**passed, "timed_out": True}, "", []), "TIMEOUT"
        )
        for code in (None, -9, True):
            self.assertEqual(
                MODULE.compilation_outcome({"exit_code": code}, "", []), "ERROR"
            )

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


def fixture_file(root, relative, text="// fixture\n"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TranslationUnitCoverageTests(unittest.TestCase):
    def test_discovery_includes_indirect_and_unreferenced_units_and_separate_native_tests(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_file(root, "xmake.lua")
            fixture_file(root, "csrc/runtime/tensor/copy.cc", '#include "bridge.hpp"\n')
            fixture_file(
                root, "csrc/runtime/tensor/bridge.hpp", '#include "../../common.hpp"\n'
            )
            fixture_file(
                root,
                "csrc/common.hpp",
                '#include "runtime/tensor/bridge.hpp"\n#include <infini/ops.h>\n',
            )
            fixture_file(root, "csrc/models/direct.cpp", "infini::ops::Copy* op;\n")
            fixture_file(
                root, "csrc/pybind11/binding.cpp", "#include <pybind11/pybind11.h>\n"
            )
            fixture_file(
                root,
                "csrc/models/NoOps.cpp",
                '// infini::ops::Copy\nconst char* s="infini::ops::Add";\n',
            )
            fixture_file(root, "test/native/unit.cpp", "infini::ops::Copy* op;\n")
            inventory = MODULE.discover_translation_units(root)
            rows = {row["path"]: row for row in inventory["production"]}
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows), sorted(rows))
            self.assertEqual(
                rows["csrc/runtime/tensor/copy.cc"]["ops_dependency"], "transitive"
            )
            self.assertEqual(
                rows["csrc/runtime/tensor/copy.cc"]["defines"], ["USE_INFINIRT_GRAPH"]
            )
            self.assertEqual(rows["csrc/models/direct.cpp"]["ops_dependency"], "direct")
            self.assertEqual(
                rows["csrc/models/NoOps.cpp"]["ops_dependency"],
                "no-literal-reference-found",
            )
            self.assertEqual(
                rows["csrc/pybind11/binding.cpp"]["external_includes"],
                ["pybind11/pybind11.h"],
            )
            self.assertEqual(rows["csrc/models/direct.cpp"]["defines"], [])
            self.assertEqual(
                inventory["out_of_scope"][0]["path"], "test/native/unit.cpp"
            )
            self.assertEqual(
                inventory["summary"]["by_target"],
                {"_infinilm": 3, "infinilm_runtime": 1},
            )
            for path, row in rows.items():
                self.assertEqual(row["source_sha256"], MODULE.sha256_file(root / path))

    def test_unclassified_extension_or_excluded_runtime_file_is_not_silently_omitted(
        self,
    ):
        for relative in (
            "csrc/new_kernel.cu",
            "csrc/runtime/nested/missed.cc",
            "csrc/runtime/missed.cpp",
        ):
            with (
                self.subTest(relative=relative),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                fixture_file(root, "xmake.lua")
                fixture_file(root, relative)
                with self.assertRaisesRegex(ValueError, "Unclassified|excluded"):
                    MODULE.discover_translation_units(root)

    def test_zero_production_units_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "csrc").mkdir()
            fixture_file(root, "xmake.lua")
            fixture_file(root, "test/native/unit.cpp")
            with self.assertRaisesRegex(ValueError, "No production"):
                MODULE.discover_translation_units(root)

    def test_complete_denominator_and_public_probes_are_mandatory(self):
        inventory = {
            "production": [{"path": "a.cpp"}, {"path": "b.cpp"}],
            "out_of_scope": [],
        }
        probes = [
            {"name": name, "status": "PASS"} for name in sorted(MODULE.PROBE_NAMES)
        ]
        passed = [{"path": name, "status": "PASS"} for name in ("a.cpp", "b.cpp")]
        result = MODULE.coverage_summary(probes, passed, inventory)
        self.assertEqual(result["status"], "COMPILE_COMPATIBLE")
        self.assertTrue(result["all_production_tus_passed"])
        for rows, public in (
            (passed[:1], probes),
            ([passed[0]] * 2, probes),
            (passed + [{"path": "extra.cpp", "status": "PASS"}], probes),
            (passed, probes[:1]),
            (passed, [probes[0]] * 2),
        ):
            self.assertEqual(
                MODULE.coverage_summary(public, rows, inventory)["status"], "ERROR"
            )
        for outcome, expected in (
            ("DEPENDENCY_BLOCKED", "INCOMPLETE"),
            ("COMPILE_FAILED", "NOT_COMPATIBLE"),
            ("TIMEOUT", "ERROR"),
            ("NOT_RUN", "ERROR"),
            ("ERROR", "ERROR"),
        ):
            rows = [passed[0], {**passed[1], "status": outcome}]
            result = MODULE.coverage_summary(probes, rows, inventory)
            self.assertEqual(result["status"], expected)
            self.assertFalse(result["all_production_tus_passed"])
        inventory["production"].append({"path": "a.cpp"})
        self.assertEqual(
            MODULE.coverage_summary(probes, passed, inventory)["status"], "ERROR"
        )


class AuditOrchestrationTests(unittest.TestCase):
    """Controlled process boundary fixtures test orchestration, not C++ compatibility."""

    def run_fixture(
        self, root, *, outcomes=None, negative_ok=True, mutate_header=False
    ):
        outcomes = outcomes or {}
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
                    "ccl_prefix",
                    "pybind11_include",
                    "python_include",
                    "output_root",
                )
            },
            compiler=sys.executable,
            timeout=10,
        )
        lm = args.sources / "InfiniLM"
        fixture_file(lm, "xmake.lua")
        for relative in (
            MODULE.ORIGINAL_SOURCE,
            "csrc/models/first.cpp",
            "csrc/pybind11/binding.cpp",
            "csrc/models/last.cpp",
        ):
            fixture_file(lm, relative)
        fixture_file(lm, "test/native/unit.cpp")
        args.source_lock.write_text("fixture source lock")
        args.deps_lock.write_text("fixture dependency lock")
        fixture_file(args.deps, "json/single_include/nlohmann/json.hpp")
        fixture_file(args.deps, "spdlog/include/spdlog/spdlog.h")
        for name, package, library, headers in (
            ("ops_prefix", "InfiniOps", "infiniops", ["infini/ops.h"]),
            (
                "rt_prefix",
                "InfiniRT",
                "infinirt",
                ["infini/rt.h", "infini/rt/device_guard.h"],
            ),
            ("ccl_prefix", "InfiniCCL", "infiniccl", ["infiniccl/infiniccl.h"]),
        ):
            prefix = getattr(args, name)
            for header in headers:
                fixture_file(prefix, "include/" + header)
            fixture_file(prefix, f"lib/cmake/{package}/{package}Config.cmake")
            (prefix / f"lib/lib{library}.so").write_bytes(b"\x7fELFfixture-only")
        fixture_file(args.pybind11_include, "pybind11/pybind11.h")
        header = fixture_file(args.python_include, "Python.h")
        checks, commands = [], []
        snapshots = {str(p): MODULE.tree_manifest(p) for p in (args.sources, args.deps)}

        def check(source, lock, **kwargs):
            checks.append(str(source))
            return {
                "status": "verified"
                if snapshots[str(source)] == MODULE.tree_manifest(source)
                else "invalid"
            }

        def execute(command, *, cwd, log_prefix, timeout):
            commands.append(command)
            name = log_prefix.name
            stdout, stderr, code = "", "", 0
            if name == "compiler-version":
                stdout = "g++ (GCC) 13.3.0\nCopyright Free Software Foundation\n"
            elif name == "negative_control":
                code, stderr = (
                    (1, "error: " + MODULE.NEGATIVE_MARKER) if negative_ok else (0, "")
                )
            elif name.startswith("tu-"):
                relative = Path(command[-1]).relative_to(lm).as_posix()
                if outcomes.get(relative) == "launch-error":
                    raise OSError("controlled process launch failure")
                code, stderr = outcomes.get(relative, (0, ""))
                if mutate_header:
                    header.write_text("changed during compile")
            out, err = (
                Path(str(log_prefix) + ".stdout.log"),
                Path(str(log_prefix) + ".stderr.log"),
            )
            out.write_text(stdout)
            err.write_text(stderr)
            return {
                "argv": command,
                "cwd": str(cwd),
                "exit_code": code,
                "timed_out": False,
                "stdout": str(out),
                "stderr": str(err),
                "stdout_sha256": MODULE.sha256_file(out),
                "stderr_sha256": MODULE.sha256_file(err),
            }

        summary = {
            "lm_operator_class_count": 53,
            "lm_operator_classes": ["Add", "Copy"],
            "configuration_types": [
                "Config",
                "GemmConfig",
                "TopkSoftmaxConfig",
                "FlashAttnWithKvcacheConfig",
            ],
        }
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(MODULE, "check_sources", side_effect=check)
            )
            stack.enter_context(
                patch.object(
                    MODULE,
                    "read_lock",
                    return_value={
                        "consumer": MODULE.PROJECTS["InfiniLM"],
                        "full_build_chain": False,
                    },
                )
            )
            stack.enter_context(
                patch.object(
                    MODULE, "collect_inventory", return_value={"summary": summary}
                )
            )
            stack.enter_context(
                patch.object(MODULE, "run_command", side_effect=execute)
            )
            report = MODULE.audit(args)
        persisted = json.loads((args.output_root / "report.json").read_text())
        self.assertEqual(report, persisted)
        self.assertEqual(len(checks), 4)
        self.assertFalse(report["sdk_qualified"])
        self.assertEqual(report["lm_link_validation"], "not-run")
        self.assertEqual(report["gpu_validation"], "not-run")
        return report, commands

    def test_all_original_units_attempted_after_failures_and_dependency_block(self):
        with tempfile.TemporaryDirectory() as directory:
            report, commands = self.run_fixture(
                Path(directory),
                outcomes={
                    "csrc/models/first.cpp": (
                        1,
                        "error: 'Copy' is not a member of 'infini::ops'",
                    ),
                    "csrc/pybind11/binding.cpp": (
                        1,
                        "fatal error: pybind11/pybind11.h: No such file or directory",
                    ),
                },
            )
            self.assertEqual(report["status"], "NOT_COMPATIBLE")
            self.assertEqual(
                report["coverage"]["translation_unit_counts"],
                {"COMPILE_FAILED": 1, "PASS": 2, "DEPENDENCY_BLOCKED": 1},
            )
            self.assertTrue(report["coverage"]["all_production_tus_attempted"])
            self.assertEqual(
                len(commands), 8
            )  # compiler identity + control + 2 public probes + all 4 TUs
            self.assertTrue(report["installed_sdks_unchanged"])
            rows = {row["path"]: row for row in report["translation_units"]}
            for path, row in rows.items():
                self.assertIn(
                    "-DUSE_INFINIRT_GRAPH", row["argv"]
                ) if path == MODULE.ORIGINAL_SOURCE else self.assertNotIn(
                    "-DUSE_INFINIRT_GRAPH", row["argv"]
                )
                self.assertEqual(
                    row["source_sha256"], MODULE.sha256_file(Path(row["source"]))
                )
            self.assertIn("ccl", report["installed_sdks_before"])
            self.assertEqual(
                set(report["additional_header_inputs_before"]),
                {"pybind11_include", "python_include"},
            )

    def test_only_complete_compilation_can_pass_and_still_does_not_qualify_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            report, _ = self.run_fixture(Path(directory))
            self.assertEqual(report["status"], "COMPILE_COMPATIBLE")
            self.assertEqual(report["coverage"]["translation_unit_counts"], {"PASS": 4})
            self.assertTrue(report["coverage"]["all_public_probes_passed"])

    def test_dependency_only_failure_is_incomplete_not_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            report, _ = self.run_fixture(
                Path(directory),
                outcomes={
                    "csrc/pybind11/binding.cpp": (
                        1,
                        "fatal error: Python.h: No such file or directory",
                    )
                },
            )
            self.assertEqual(report["status"], "INCOMPLETE")
            self.assertFalse(report["coverage"]["all_production_tus_passed"])

    def test_failed_control_leaves_all_units_explicitly_not_run(self):
        with tempfile.TemporaryDirectory() as directory:
            report, commands = self.run_fixture(Path(directory), negative_ok=False)
            self.assertEqual(report["status"], "ERROR")
            self.assertEqual(
                report["coverage"]["translation_unit_counts"], {"NOT_RUN": 4}
            )
            self.assertFalse(report["coverage"]["all_production_tus_attempted"])
            self.assertEqual(len(commands), 2)

    def test_process_launch_error_does_not_skip_other_units(self):
        with tempfile.TemporaryDirectory() as directory:
            report, commands = self.run_fixture(
                Path(directory), outcomes={"csrc/models/first.cpp": "launch-error"}
            )
            self.assertEqual(report["status"], "ERROR")
            self.assertEqual(
                report["coverage"]["translation_unit_counts"], {"ERROR": 1, "PASS": 3}
            )
            self.assertEqual(len(commands), 8)

    def test_changed_optional_dependency_invalidates_otherwise_passing_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            report, _ = self.run_fixture(Path(directory), mutate_header=True)
            self.assertEqual(report["status"], "INVALID")
            self.assertFalse(report["additional_header_inputs_unchanged"])


if __name__ == "__main__":
    unittest.main()
