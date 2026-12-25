"""Exercise the actual MetaX source package with a host-only CMake target."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "legacy/providers/metax/extensions/pilot"
PACKAGE_HELPER = ROOT / "cmake/ProviderPackages.cmake"
KERNEL = "native/cuda/metax/ops/add/kernel.h"
HELPER = "native/cuda/ops/add/kernel.cuh"
SECOND = "native/cuda/metax/ops/copy/kernel.h"


class IncrementalSourceTests(unittest.TestCase):
    def setUp(self):
        self.cmake = os.environ.get("INFINIOPS_TEST_CMAKE") or shutil.which("cmake")
        if not self.cmake:
            self.skipTest("CMake integration requires INFINIOPS_TEST_CMAKE or cmake on PATH")
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name).resolve()
        self.package = self.root / "legacy/providers/metax/extensions/package with spaces"
        self.providers = self.package / "providers"
        self.providers.mkdir(parents=True)
        self.legacy_wrapper = self.root / "legacy/providers/metax/copy.cc"
        self.legacy_wrapper.parent.mkdir(parents=True, exist_ok=True)
        adapter = Path("legacy/cmake/MetaxPilot.cmake")
        (self.root / adapter.parent).mkdir(parents=True)
        shutil.copyfile(ROOT / adapter, self.root / adapter)
        self.legacy_wrapper.write_text("// external to the pilot package\n", encoding="utf-8")
        for name in ("add.cc", "fill.cc", "rms_norm.cc", "silu_and_mul.cc"):
            self.legacy_wrapper.with_name(name).write_text("// independent provider inputs\n",
                                                           encoding="utf-8")
        for name in ("prepare_source.py", "provider-package.cmake"):
            shutil.copyfile(PACKAGE / name, self.package / name)
        layout = Path("providers/common/cuda_style/gemm/layout.h")
        (self.root / layout.parent).mkdir(parents=True, exist_ok=True)
        (self.root / layout).write_text("// fixture layout\n")
        verifier_impl = Path("providers/metax/maca/VerifySDK.cmake")
        (self.root / verifier_impl.parent).mkdir(parents=True)
        shutil.copyfile(ROOT / verifier_impl, self.root / verifier_impl)
        self.source = self.root / "pinned source"
        self.lock = self.root / "pinned lock.json"
        self.build = self.root / "build"
        self.output = self.build / "generated/metax-pilot-native"
        files = {}
        for name, data in (
            (KERNEL, f'#include "{HELPER}"\n'.encode()),
            (HELPER, b"// fixed Add arithmetic\n"),
            (SECOND, b"// fixed Copy kernel\n"),
        ):
            path = self.source / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files[f"src/{name}"] = hashlib.sha256(data).hexdigest()
        self.lock.write_text(json.dumps({"projects": {"InfiniOps": {
            "revision": "fixture", "files": files,
        }}}), encoding="utf-8")
        (self.providers / "add.cc").write_text(f'#include "{KERNEL}"\n', encoding="utf-8")
        self.root.joinpath("CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\n"
            "project(MetaXIncrementalSource LANGUAGES CXX)\n"
            "add_library(infiniops_build_settings INTERFACE)\n"
            f'include("{PACKAGE_HELPER.as_posix()}")\n'
            "set(INFINIOPS_ENABLE_LM_COMPAT ON)\n"
            "include(legacy/cmake/MetaxPilot.cmake)\n"
            f'set(PILOT_OLD_SOURCE "{self.source.as_posix()}")\n'
            f'set(PILOT_STACK_LOCK "{self.lock.as_posix()}")\n'
            # The host target exercises regeneration without compiling MACA sources.
            "function(configure_metax)\n"
            '  set(CMAKE_CXX_COMPILER "fixture-mxcc")\n'
            f'  include("{self.package.as_posix()}/provider-package.cmake")\n'
            "endfunction()\n"
            "configure_metax()\n"
            "set_target_properties(infiniops_package_metax_pilot PROPERTIES EXCLUDE_FROM_ALL TRUE)\n"
            "add_custom_target(read_imported ALL COMMAND ${CMAKE_COMMAND} -E cat\n"
            f'  "{(self.output / HELPER).as_posix()}" VERBATIM)\n',
            encoding="utf-8",
        )
        args = [self.cmake, "-S", str(self.root), "-B", str(self.build),
                f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}"]
        if cxx := os.environ.get("INFINIOPS_TEST_CXX"):
            args.append(f"-DCMAKE_CXX_COMPILER={Path(cxx).as_posix()}")
        if ninja := os.environ.get("INFINIOPS_TEST_NINJA"):
            args.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={Path(ninja).as_posix()}"])
        self.succeeded(self.run_command(args))
        self.succeeded(self.build_target())

    def run_command(self, args):
        return subprocess.run(args, text=True, encoding="utf-8", errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)

    def build_target(self):
        return self.run_command([self.cmake, "--build", str(self.build), "--target", "read_imported"])

    def succeeded(self, result):
        self.assertEqual(result.returncode, 0, result.stdout)

    def generated_files(self):
        return {path.relative_to(self.output).as_posix(): path.read_bytes()
                for path in self.output.rglob("*") if path.is_file()}

    def test_build_rejects_transitive_drift_without_provider_edit(self):
        before = self.generated_files()
        (self.source / "src" / HELPER).write_bytes(b"// unapproved replacement\n")
        result = self.build_target()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("fixed source hash mismatch: " + HELPER, result.stdout)
        self.assertEqual(self.generated_files(), before)

    def test_build_rechecks_lock_and_importer(self):
        importer = self.package / "prepare_source.py"
        with importer.open("a", encoding="utf-8") as stream:
            stream.write('\nimport sys\nprint("fixture importer reran", file=sys.stderr)\n')
        result = self.build_target()
        self.succeeded(result)
        self.assertIn("fixture importer reran", result.stdout)
        before = self.generated_files()
        lock = json.loads(self.lock.read_text(encoding="utf-8"))
        lock["projects"]["InfiniOps"]["files"][f"src/{HELPER}"] = "0" * 64
        self.lock.write_text(json.dumps(lock), encoding="utf-8")
        result = self.build_target()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("fixed source hash mismatch: " + HELPER, result.stdout)
        self.assertEqual(self.generated_files(), before)

    def test_add_remove_provider_updates_owned_closure(self):
        before = self.generated_files()
        self.assertEqual(set(before), {KERNEL, HELPER, "source-audit.json"})
        provider = self.providers / "copy.cc"
        provider.write_text(f'#include "{SECOND}"\n', encoding="utf-8")
        self.succeeded(self.build_target())
        self.assertTrue((self.output / SECOND).is_file())
        provider.unlink()
        self.succeeded(self.build_target())
        self.assertEqual(self.generated_files(), before)
        (self.source / "src" / SECOND).write_bytes(b"// retired source\n")
        self.succeeded(self.build_target())

    def test_legacy_wrapper_outside_package_contributes_to_closure(self):
        self.legacy_wrapper.write_text(f'#include "{SECOND}"\n', encoding="utf-8")
        self.succeeded(self.build_target())
        self.assertTrue((self.output / SECOND).is_file())
        audit = json.loads((self.output / "source-audit.json").read_text())
        relative = Path(os.path.relpath(self.legacy_wrapper, self.providers)).as_posix()
        self.assertEqual(audit["provider_translation_units"][relative]["native_references"], [SECOND])
        self.legacy_wrapper.unlink()
        result = self.build_target()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("missing or unsupported provider translation unit", result.stdout)

    def test_explicit_platform_packages_are_reused_by_compatibility_recipe(self):
        packages = [
            ("maca/add", "metax_maca_add"),
            ("maca/rms_norm", "metax_maca_rms_norm"),
            ("native/copy", "metax_native_copy"),
            ("maca/silu_and_mul", "metax_maca_silu_and_mul"),
            ("maca/fill", "metax_maca_fill"),
        ]
        includes = []
        private_paths = []
        for path, name in packages:
            directory = self.root / "providers/metax" / path
            directory.mkdir(parents=True)
            entry = directory / "provider-package.cmake"
            (directory / "native.cc").write_text("// native package fixture\n", encoding="utf-8")
            registration = (
                f'infiniops_add_provider_package(NAME {name} ROOT "${{CMAKE_CURRENT_LIST_DIR}}" '
                'LANGUAGES CXX CUDA_RUNTIME maca SOURCES native.cc)\n'
            )
            if path in {"maca/fill", "maca/silu_and_mul"}:
                pinned = (self.build / "generated" / name).as_posix()
                private_paths.append(pinned)
                registration += (
                    f'set_property(TARGET infiniops_package_{name} PROPERTY '
                    f'INFINIOPS_METAX_PINNED_INCLUDE_DIR "{pinned}")\n'
                )
            entry.write_text(registration, encoding="utf-8")
            includes.append(f'include("{entry.as_posix()}")\n')

        cmake = self.root / "CMakeLists.txt"
        original = cmake.read_text(encoding="utf-8")
        attachment = "configure_metax()\n"
        sdk = self.root / "maca"
        for file in (sdk / "lib/libmcruntime.so", sdk / "include/mcr/mc_runtime.h"):
            file.parent.mkdir(parents=True)
            file.touch()
        backend = (
            "set(InfiniRT_WITH_METAX ON)\n"
            f'set(InfiniRT_METAX_ROOT "{sdk.as_posix()}")\n'
            "add_library(InfiniRT::BackendRuntime INTERFACE IMPORTED)\n"
            "set_target_properties(InfiniRT::BackendRuntime PROPERTIES\n"
            f'  INTERFACE_LINK_LIBRARIES "{(sdk / "lib/libmcruntime.so").as_posix()}"\n'
            f'  INTERFACE_INCLUDE_DIRECTORIES "{(sdk / "include").as_posix()}")\n'
        )
        checks = [
            "get_target_property(_private infiniops_package_metax_pilot INCLUDE_DIRECTORIES)\n",
            *(
                f'if(NOT "{path}" IN_LIST _private)\n'
                '  message(FATAL_ERROR "Compatibility target lost its verified source include")\n'
                'endif()\n'
                for path in private_paths
            ),
        ]
        cmake.write_text(
            original.replace(attachment, backend + "".join(includes)
                             + attachment + "".join(checks)),
            encoding="utf-8",
        )
        self.succeeded(self.run_command([self.cmake, "-S", str(self.root), "-B", str(self.build)]))


if __name__ == "__main__":
    unittest.main()
