"""CMake SDK consumption, runtime pins, reconfiguration and wrong-ABI rejection."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SdkAbiTests(unittest.TestCase):
    def setUp(self):
        self.cmake = os.environ.get("INFINIOPS_TEST_CMAKE") or shutil.which("cmake")
        self.compiler = os.environ.get("INFINIOPS_TEST_CXX") or shutil.which("g++")
        self.generator = os.environ.get("INFINIOPS_TEST_GENERATOR", "Ninja")
        self.ninja = (
            os.environ.get("INFINIOPS_TEST_MAKE_PROGRAM")
            or os.environ.get("INFINIOPS_TEST_NINJA")
            or shutil.which("ninja")
        )
        if not all((self.cmake, self.compiler, self.ninja)):
            self.skipTest("CMake/CXX/Ninja integration tools required by CTest")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = dict(os.environ)
        self.env["PATH"] = (
            str(Path(self.compiler).parent) + os.pathsep + self.env.get("PATH", "")
        )

    def run_command(self, command, reject=None):
        result = subprocess.run(
            list(map(str, command)),
            capture_output=True,
            text=True,
            env=self.env,
            timeout=120,
        )
        output = result.stdout + result.stderr
        if reject is None:
            self.assertEqual(result.returncode, 0, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
            self.assertIn(reject, output)
        return output

    def configure(self, source, build, *extra, reject=None):
        return self.run_command(
            [
                self.cmake,
                "-S",
                source,
                "-B",
                build,
                "-G",
                self.generator,
                "-DCMAKE_MAKE_PROGRAM=" + self.ninja.replace("\\", "/"),
                "-DCMAKE_CXX_COMPILER=" + self.compiler.replace("\\", "/"),
                "-DCMAKE_BUILD_TYPE=Release",
                *extra,
            ],
            reject,
        )

    def test_runtime_revision_and_binary_pin(self):
        source, build = self.root / "source", self.root / "build"
        source.mkdir()
        runtime = source / "runtime.bin"
        runtime.write_bytes(b"selected runtime")
        digest = hashlib.sha256(runtime.read_bytes()).hexdigest()
        (source / "marker.cc").write_text("int marker() { return 1; }\n")
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\nproject(PinProbe LANGUAGES CXX)\n"
            "add_library(InfiniRT::infinirt UNKNOWN IMPORTED)\n"
            "set_property(TARGET InfiniRT::infinirt PROPERTY IMPORTED_LOCATION "
            '"${CMAKE_SOURCE_DIR}/runtime.bin")\n'
            "add_library(sdk STATIC marker.cc)\n"
            f'include("{(ROOT / "cmake/RuntimeProvenance.cmake").as_posix()}")\n'
            "infiniops_configure_rt_provenance(sdk)\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/revision" "${INFINIOPS_RT_REVISION}")\n'
            'install(CODE "${_infiniops_rt_preflight}")\n'
        )
        revision, other = "ab" * 20, "cd" * 20
        pin = [
            f"-DINFINIOPS_PINNED_RT_REVISION={revision}",
            f"-DINFINIOPS_PINNED_RT_SHA256={digest}",
        ]
        mismatch = "InfiniRT_SOURCE_REVISION"

        # A reported commit alone must not create an Ops pin.
        self.configure(source, build, f"-DInfiniRT_SOURCE_REVISION={other}")
        self.assertEqual((build / "revision").read_text(), "")
        self.configure(source, build, f"-D_infiniops_profile_rt_revision={other}")
        self.assertEqual((build / "revision").read_text(), other)
        self.configure(source, build, f"-D_infiniops_profile_rt_revision={revision}", reject=mismatch)
        self.configure(source, build, "-U_infiniops_profile_rt_revision", *pin, reject=mismatch)
        self.configure(source, build, f"-DInfiniRT_SOURCE_REVISION={other.upper()}", *pin, reject=mismatch)

        for reported in (revision, revision.upper(), "archive-1.2", other[:12], "", None, "unknown"):
            with self.subTest(reported=reported):
                option = ("-UInfiniRT_SOURCE_REVISION" if reported is None
                          else f"-DInfiniRT_SOURCE_REVISION={reported}")
                self.configure(source, build, option, *pin)
                self.assertEqual((build / "revision").read_text(), revision)

        # Even an unknown descriptor must retain both binary checks.
        for stage in ("--build", "--install"):
            self.run_command([self.cmake, stage, build, "--config", "Release"])
        runtime.write_bytes(b"changed after configuration")
        for stage in ("--build", "--install"):
            self.run_command(
                [self.cmake, stage, build, "--config", "Release"],
                "does not match the pinned SHA-256",
            )

    def test_exported_dual_abi_and_same_build_reconfiguration(self):
        source, build, sdk = (self.root / name for name in ("source", "build", "sdk"))
        source.mkdir()
        (source / "marker.h").write_text(
            "#pragma once\n#include <infini/ops/export.h>\nINFINIOPS_API std::string marker();\n"
        )
        (source / "marker.cc").write_text(
            '#include "marker.h"\nstd::string marker(){return "real shared string";}\n'
        )
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\nproject(AbiProbe LANGUAGES CXX)\n"
            f'include("{(ROOT / "cmake/LibStdCppAbi.cmake").as_posix()}")\n'
            'infiniops_configure_abi("${CMAKE_BINARY_DIR}/include")\n'
            'file(WRITE "${CMAKE_BINARY_DIR}/stdlib.txt" "${INFINIOPS_CXX_STDLIB}:${INFINIOPS_LIBSTDCXX_ABI}")\n'
            "add_library(sdk SHARED marker.cc)\ninfiniops_apply_abi(sdk PUBLIC)\n"
            "target_compile_definitions(sdk PRIVATE INFINIOPS_BUILDING_LIBRARY=1)\n"
            "target_include_directories(sdk PUBLIC $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include> "
            f"$<BUILD_INTERFACE:{(ROOT / 'include').as_posix()}> $<INSTALL_INTERFACE:include>)\n"
            "install(TARGETS sdk EXPORT MarkerTargets RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)\n"
            "install(EXPORT MarkerTargets NAMESPACE Marker:: DESTINATION lib/cmake/Marker)\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/MarkerConfig.cmake" "include(\\"\\${CMAKE_CURRENT_LIST_DIR}/MarkerTargets.cmake\\")\\n")\n'
            'install(FILES "${CMAKE_BINARY_DIR}/MarkerConfig.cmake" DESTINATION lib/cmake/Marker)\n'
            "install(FILES marker.h DESTINATION include)\n"
            f'install(FILES "{(ROOT / "include/infini/ops/export.h").as_posix()}" '
            '"${CMAKE_BINARY_DIR}/include/infini/ops/abi_config.h" DESTINATION include/infini/ops)\n'
        )
        consumer = self.root / "consumer"
        consumer.mkdir()
        (consumer / "main.cc").write_text(
            '#include <marker.h>\nint main(){return marker()=="real shared string" ? 0 : 1;}\n'
        )
        (consumer / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\nproject(Consumer LANGUAGES CXX)\n"
            "find_package(Marker CONFIG REQUIRED)\nadd_executable(consumer main.cc)\n"
            "target_link_libraries(consumer PRIVATE Marker::sdk)\n"
        )
        for abi in (0, 1):
            self.configure(
                source,
                build,
                f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={abi}",
                f"-DCMAKE_INSTALL_PREFIX={sdk.as_posix()}",
            )
            if not (build / "stdlib.txt").read_text().startswith("libstdc++:"):
                self.skipTest(
                    "dual ABI cases require libstdc++; compiler was actually probed"
                )
            self.assertEqual((build / "stdlib.txt").read_text(), f"libstdc++:{abi}")
            self.run_command([self.cmake, "--build", build])
            self.run_command([self.cmake, "--install", build])
            good = self.root / f"consumer-{abi}"
            self.configure(consumer, good, f"-DCMAKE_PREFIX_PATH={sdk.as_posix()}")
            self.run_command([self.cmake, "--build", good])
            self.env["PATH"] = str(sdk / "bin") + os.pathsep + self.env["PATH"]
            self.env["LD_LIBRARY_PATH"] = str(sdk / "lib")
            self.run_command(
                [good / ("consumer.exe" if os.name == "nt" else "consumer")]
            )
            wrong = self.root / f"wrong-{abi}"
            self.configure(
                consumer,
                wrong,
                f"-DCMAKE_PREFIX_PATH={sdk.as_posix()}",
                f"-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI={1 - abi}",
            )
            self.run_command(
                [self.cmake, "--build", wrong], "InfiniOps SDK libstdc++ ABI mismatch"
            )
        (sdk / "include/infini/ops/abi_config.h").unlink()
        self.run_command(
            [
                self.compiler,
                "-std=c++17",
                "-fsyntax-only",
                "-DINFINIOPS_REQUIRE_ABI_CONFIG=1",
                "-I" + str(sdk / "include"),
                consumer / "main.cc",
            ],
            "InfiniOps installed SDK ABI configuration header is missing",
        )

    def test_cuda_host_abi_same_build_recheck_and_wrong_direct_compile(self):
        nvcc = os.environ.get("INFINIOPS_TEST_CUDA")
        if not nvcc:
            self.skipTest("CUDA compiler checks run in the NVIDIA CTest recipe")
        source, build = self.root / "cuda-source", self.root / "cuda-build"
        source.mkdir()
        (source / "probe.cu").write_text(
            "#include <infini/ops/export.h>\nint marker(){return 1;}\n"
        )
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.18)\nproject(CudaAbiProbe LANGUAGES CXX CUDA)\n"
            "add_library(InfiniRT::infinirt INTERFACE IMPORTED)\n"
            "set_property(TARGET InfiniRT::infinirt PROPERTY INTERFACE_COMPILE_FEATURES cxx_std_17)\n"
            f'include("{(ROOT / "cmake/LibStdCppAbi.cmake").as_posix()}")\n'
            'infiniops_configure_abi("${CMAKE_BINARY_DIR}/include")\n'
            "add_library(probe OBJECT probe.cu)\ninfiniops_apply_abi(probe PRIVATE)\n"
            'target_include_directories(probe PRIVATE "${CMAKE_BINARY_DIR}/include" '
            f'"{(ROOT / "include").as_posix()}")\n'
        )
        common = [
            "-DCMAKE_CUDA_COMPILER=" + nvcc.replace("\\", "/"),
            "-DCMAKE_CUDA_ARCHITECTURES=80",
        ]
        self.configure(
            source,
            build,
            *common,
            "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0",
            "-DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0",
        )
        self.run_command([self.cmake, "--build", build])
        self.configure(
            source,
            build,
            *common,
            "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0",
            "-DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1",
            reject="InfiniOps CXX/CUDA standard-library ABI mismatch",
        )
        self.configure(
            source,
            build,
            *common,
            "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1",
            "-DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1",
        )
        self.run_command([self.cmake, "--build", build])
        self.run_command(
            [
                nvcc,
                "--compile",
                "-std=c++17",
                "-D_GLIBCXX_USE_CXX11_ABI=0",
                "-DINFINIOPS_REQUIRE_ABI_CONFIG=1",
                "-I" + str(build / "include"),
                "-I" + str(ROOT / "include"),
                source / "probe.cu",
                "-o",
                self.root / "wrong.o",
            ],
            "InfiniOps SDK libstdc++ ABI mismatch",
        )


if __name__ == "__main__":
    unittest.main()
