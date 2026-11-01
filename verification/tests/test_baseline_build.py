"""Offline plan, integrity, failure and simulated execution tests; no CUDA runs."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from conformance import baseline_build as builder
from conformance.sources import (
    PROJECTS,
    archive_filename,
    manifest_digest,
    tree_manifest,
)


def put(root, relative, data=b"content\n"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class BaselineBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "sources"
        lock = {"format_version": 1, "kind": "infiniops-source-stack", "projects": {}}
        for name, identity in PROJECTS.items():
            put(self.source / name, "CMakeLists.txt")
            if name == "InfiniOps":
                put(
                    self.source / name,
                    builder.PROFILE,
                    b'{"add":{"implementations":[0]}}\n',
                )
            files = tree_manifest(self.source / name)
            lock["projects"][name] = {
                **identity,
                "archive_filename": archive_filename(name, identity),
                "archive_sha256": "a" * 64,
                "source_manifest_sha256": manifest_digest(files),
                "files": files,
            }
        self.lock = self.root / "source.lock.json"
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        self.artifacts = self.root / "artifacts"
        for name in builder.COMPONENTS:
            if name not in ("sampling", "tvm_ffi"):
                put(self.artifacts / name, "LICENSE")
        hashes = {}
        for name, relative in builder.LIBRARY_PATHS.items():
            data = b"\x7fELF-" + name.encode()
            put(self.artifacts / name, relative, data)
            hashes[name] = hashlib.sha256(data).hexdigest()
            package = "flashinfer_jit_cache" if name == "sampling" else "apache_tvm_ffi"
            version = "0.6.7+cu128" if name == "sampling" else "0.1.10"
            metadata = f"Name: {package}\nVersion: {version}\n".encode()
            put(
                self.artifacts / name,
                f"{package}-{version}.dist-info/METADATA",
                metadata,
            )
            put(
                self.artifacts / name,
                f"{package}-{version}.dist-info/RECORD",
                b"record\n",
            )
        put(self.artifacts / "nccl", "include/nccl.h", b"#define NCCL_MAJOR 2\n")
        put(self.artifacts / "nccl", "lib/libnccl.so", b"\x7fELF-nccl")
        self.manifest = self.root / "artifacts.lock.json"
        self.refresh_artifacts()
        self.addCleanup(patch.stopall)
        patch.object(builder, "LIBRARY_SHA256", hashes).start()
        self.output = self.root / "output"
        self.config = {
            "schema_version": 1,
            "source_root": str(self.source),
            "source_lock": str(self.lock),
            "artifact_root": str(self.artifacts),
            "artifact_manifest": str(self.manifest),
            "output_root": str(self.output),
            "jobs": 4,
            "toolchain": {
                name: str(self.root / "tools" / name) for name in builder.TOOLS
            },
        }

    def refresh_artifacts(self):
        components = {}
        for name in builder.COMPONENTS:
            files = tree_manifest(self.artifacts / name)
            components[name] = {
                "path": name,
                "files": files,
                "manifest_sha256": manifest_digest(files),
            }
        self.manifest.write_text(
            json.dumps({"schema_version": 1, "components": components}),
            encoding="utf-8",
        )

    def runner(self, argv, *, cwd, env, log_path, timeout):
        probe = Path(log_path).stem
        responses = {
            "probe-cmake": "cmake version 3.31.6\n",
            "probe-cc": "13.3.0\n",
            "probe-cxx": "13.3.0\n",
            "probe-nvcc": "Cuda compilation tools, release 12.9, V12.9.86\n",
            "probe-python": "Python 3.12.9\n",
            "probe-ninja": "1.11.1\n",
            "probe-patch": "GNU patch 2.7.6\n",
        }
        Path(log_path).write_text(
            responses.get(probe, "simulated success\n"), encoding="utf-8"
        )
        if probe == "InfiniCCL-install":
            for relative in builder.EXPECTED_INSTALL:
                target = self.output / "sdk" / relative
                if not target.exists():
                    put(
                        self.output / "sdk", relative, b"simulated installed artifact\n"
                    )
        return {"returncode": 0, "seconds": 0.0}

    def execute(self, runner=None):
        with (
            patch.object(builder.platform, "system", return_value="Linux"),
            patch.object(builder.platform, "machine", return_value="x86_64"),
        ):
            return builder.build_sdk(
                self.config, dry_run=False, runner=runner or self.runner
            )

    def test_dry_run_validates_without_writes_and_preserves_order(self):
        before = tree_manifest(self.source)
        plan = builder.build_sdk(self.config)
        self.assertEqual(plan["status"], "PLANNED")
        self.assertFalse(plan["sdk_built"])
        self.assertFalse(self.output.exists())
        self.assertEqual(tree_manifest(self.source), before)
        self.assertEqual(
            [entry["id"] for entry in plan["commands"]],
            [
                f"{name}-{step}"
                for name in builder.SOURCE_PROJECTS
                for step in ("configure", "build", "install")
            ],
        )
        for command in plan["commands"]:
            if command["id"].endswith("configure"):
                self.assertIn(
                    "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0", command["argv"]
                )
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=80", command["argv"])
                self.assertIn("-DFETCHCONTENT_FULLY_DISCONNECTED=ON", command["argv"])
                self.assertIn(
                    str(self.output / "work-sources"), " ".join(command["argv"])
                )
        ops = next(
            c["argv"] for c in plan["commands"] if c["id"] == "InfiniOps-configure"
        )
        for dependency in (
            "CUTLASS",
            "FLASH_ATTENTION",
            "FLASH_ATTENTION_CUTLASS",
            "VLLM_MARLIN",
            "NLOHMANN_JSON",
        ):
            self.assertTrue(
                any(
                    a.startswith(f"-DFETCHCONTENT_SOURCE_DIR_{dependency}=")
                    for a in ops
                )
            )
        self.assertIn("-DBUILD_NVIDIA_W4_MARLIN=ON", ops)
        self.assertIn("-DCMAKE_DISABLE_FIND_PACKAGE_nlohmann_json=ON", ops)
        ccl = next(c["argv"] for c in plan["commands"] if c["id"] == "InfiniCCL-configure")
        self.assertIn(f"-DNCCL_INC={self.output / 'dependencies/nccl/include'}", ccl)
        self.assertNotIn(f"-DNCCL_INC={self.output / 'sdk/include'}", ccl)

    def test_missing_json_closure_is_rejected_before_configure(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["components"].pop("nlohmann_json")
        self.manifest.write_text(json.dumps(manifest))
        self.assertEqual(builder.build_sdk(self.config)["status"], "INVALID")
        self.assertFalse(self.output.exists())

    def test_existing_output_and_overlap_rejected(self):
        self.output.mkdir()
        self.assertEqual(builder.build_sdk(self.config)["status"], "INVALID")
        self.config["output_root"] = str(self.source / "new-output")
        self.assertEqual(builder.build_sdk(self.config)["status"], "INVALID")
        self.assertFalse((self.source / "new-output").exists())

    def test_source_and_artifact_tampering_prevents_commands(self):
        put(self.source / "InfiniOps", "CMakeLists.txt", b"changed")
        report = builder.build_sdk(self.config)
        self.assertEqual(report["status"], "INVALID")
        self.assertFalse(self.output.exists())
        put(self.source / "InfiniOps", "CMakeLists.txt")
        put(self.artifacts / "cutlass", "LICENSE", b"changed")
        self.assertEqual(builder.build_sdk(self.config)["status"], "INVALID")

    def test_rehashed_wrong_binary_or_metadata_is_rejected(self):
        put(self.artifacts / "sampling", builder.LIBRARY_PATHS["sampling"], b"wrong")
        self.refresh_artifacts()
        report = builder.build_sdk(self.config)
        self.assertEqual(report["status"], "INVALID")
        self.assertIn("Pinned binary", report["errors"][0])

    def test_rehashed_wrong_package_metadata_is_rejected(self):
        metadata = next((self.artifacts / "tvm_ffi").glob("*.dist-info/METADATA"))
        metadata.write_text("Name: apache-tvm-ffi\nVersion: 0.2.0\n", encoding="utf-8")
        self.refresh_artifacts()
        report = builder.build_sdk(self.config)
        self.assertEqual(report["status"], "INVALID")
        self.assertIn("metadata mismatch", report["errors"][0])

    def test_artifact_change_after_commands_invalidates_build(self):
        def mutate(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "InfiniCCL-install":
                put(self.artifacts / "cutlass", "new-header.h")
            return result

        report = self.execute(mutate)
        self.assertFalse(report["sdk_built"])
        self.assertEqual(report["status"], "FAILED")
        self.assertTrue(
            any("Post-build integrity" in error for error in report["errors"])
        )

    def test_all_success_is_build_only_with_logs_and_source_protection(self):
        before = tree_manifest(self.source)
        report = self.execute()
        self.assertEqual(report["status"], "BUILT", report)
        self.assertTrue(report["sdk_built"])
        self.assertFalse(report["sdk_qualified"])
        self.assertEqual(report["scope"], "sdk-build-only")
        self.assertEqual(len(report["results"]), 16)
        self.assertEqual(tree_manifest(self.source), before)
        self.assertTrue((self.output / "report.json").is_file())
        self.assertEqual(report["source_after"]["status"], "verified")

    def test_failed_command_stops_and_reports_failure(self):
        def fail(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "InfiniOps-build":
                result["returncode"] = 2
            return result

        report = self.execute(fail)
        self.assertEqual(report["status"], "FAILED")
        self.assertFalse(report["sdk_built"])
        self.assertEqual(report["results"][-1]["id"], "InfiniOps-build")
        self.assertEqual(report["source_after"]["status"], "verified")
        self.assertTrue((self.output / "report.json").exists())

    def test_input_source_mutation_invalidates_otherwise_successful_build(self):
        def mutate(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "InfiniCCL-install":
                put(self.source / "InfiniRT", "unexpected", b"must be detected")
            return result

        report = self.execute(mutate)
        self.assertEqual(report["status"], "FAILED")
        self.assertFalse(report["sdk_built"])
        self.assertEqual(report["source_after"]["status"], "mismatch")

    def test_work_copy_generated_files_are_allowed(self):
        def generate(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "InfiniRT-configure":
                put(self.output / "work-sources/InfiniRT", "generated/include/header.h")
            return result

        self.assertTrue(self.execute(generate)["sdk_built"])
        self.assertFalse((self.source / "InfiniRT/generated").exists())

    def test_wrong_tool_version_or_missing_installed_file_cannot_pass(self):
        def wrong(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "probe-cmake":
                Path(kwargs["log_path"]).write_text(
                    "cmake version 4.0.0\n", encoding="utf-8"
                )
            return result

        report = self.execute(wrong)
        self.assertFalse(report["sdk_built"])
        self.assertEqual(report["results"][-1]["id"], "probe-cmake")
        self.output = self.root / "output-second"
        self.config["output_root"] = str(self.output)

        def missing(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            if Path(kwargs["log_path"]).stem == "InfiniCCL-install":
                (self.output / "sdk/lib/libinfiniops.so").unlink()
            return result

        self.assertFalse(self.execute(missing)["sdk_built"])

    def test_non_linux_execution_rejected_without_creating_output(self):
        with patch.object(builder.platform, "system", return_value="Windows"):
            report = builder.build_sdk(self.config, dry_run=False, runner=self.runner)
        self.assertEqual(report["status"], "INVALID")
        self.assertFalse(self.output.exists())

    def test_manifest_traversal_and_malformed_config_rejected(self):
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        manifest["components"]["cutlass"]["path"] = "../escape"
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(builder.build_sdk(self.config)["status"], "INVALID")
        bad = copy.deepcopy(self.config)
        bad["jobs"] = True
        self.assertEqual(builder.build_sdk(bad)["status"], "INVALID")


if __name__ == "__main__":
    unittest.main()
