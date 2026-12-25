"""Exercise the provider lock with a standalone CMake package and no InfiniRT."""
import hashlib
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


MODULES = Path(__file__).resolve().parents[1] / "cmake"
PROJECT = """\
cmake_minimum_required(VERSION 3.18)
project(provider_lock_test LANGUAGES CXX)
add_library(infiniops_build_settings INTERFACE)
include("${MODULES}/ProviderPackages.cmake")
include("${MODULES}/ProviderSourceLock.cmake")
set(pkg "${CMAKE_CURRENT_SOURCE_DIR}/external/copy")
infiniops_add_provider_package(NAME probe ROOT "${pkg}" SOURCES run.cc
  ${EXTRA})
set(_provider_package_targets infiniops_package_probe)
get_target_property(sources infiniops_package_probe INFINIOPS_PROVIDER_SOURCES)
get_target_property(public_headers infiniops_package_probe INFINIOPS_PUBLIC_HEADERS)
# Package roots are canonicalized, including /var and /private/var aliases.
get_filename_component(expected_source "${pkg}/run.cc" REALPATH)
if(NOT sources STREQUAL expected_source OR public_headers)
  message(FATAL_ERROR "Private headers leaked into registration or installation")
endif()
infiniops_write_provider_lock("${CMAKE_BINARY_DIR}/providers.sha256")
"""
EXTRA = "PRIVATE_HEADERS;a/rows.h;b/rows.h;../common/rows.h;../../common/rows.h;a/rows.h"


def record(path, name):
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}"


class ProviderLock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="provider lock ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        self.pkg = self.src / "external/copy"
        self.build = self.root / "build"
        self.lock = self.build / "providers.sha256"
        self.expected = self.root / "expected.sha256"
        for name in ("a/rows.h", "b/rows.h", "../common/rows.h", "../../common/rows.h"):
            header = self.pkg / name
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_bytes(b"#pragma once\n")
        (self.src / "CMakeLists.txt").write_bytes(PROJECT.encode())
        # No include: only CMAKE_CONFIGURE_DEPENDS can invalidate the lock.
        unit = self.pkg / "run.cc"
        unit.write_bytes(b"int probe() { return 0; }\n")
        self.source_record = record(unit, "package/probe/run.cc")

    def cmake(self, *args, error=None):
        cmake = os.environ.get("INFINIOPS_TEST_CMAKE") or "cmake"
        result = subprocess.run([cmake, *args], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stdout)

    def configure(self, extra, expected="", error=None):
        generator = os.environ.get("INFINIOPS_TEST_GENERATOR") or "Ninja"
        tools = []
        for key, var in (("CXX_COMPILER", "CXX"), ("MAKE_PROGRAM", "MAKE_PROGRAM")):
            value = os.environ.get("INFINIOPS_TEST_" + var)
            if value:
                tools.append(f"-DCMAKE_{key}={Path(value).as_posix()}")
        self.cmake("-G", generator, *tools, "-S", self.src, "-B", self.build,
                   f"-DMODULES={MODULES.as_posix()}", f"-DEXTRA={extra}",
                   f"-DINFINIOPS_EXPECTED_PROVIDER_LOCK={expected}", error=error)

    def test_capture_policy_inheritance(self):
        discover = (MODULES.parent / "tuning/Discover.cmake").as_posix()
        if not Path(discover).exists():
            self.skipTest("tuning module was omitted")
        fixture = """
set(_selected_public_contracts movement/test)
set(_contract_files test.json)
foreach(t IN ITEMS owner external other)
  add_library(${t} INTERFACE)
  set_target_properties(${t} PROPERTIES INFINIOPS_PACKAGE_ROOT "${pkg}/${t}"
    INFINIOPS_REQUIRED_CONTRACTS movement/test)
endforeach()
set_target_properties(owner other PROPERTIES INFINIOPS_TUNING_TARGET id.h)
set_target_properties(external PROPERTIES INFINIOPS_TUNING_IDS external.test
  INFINIOPS_TUNING_CAPTURE ON)
set(_provider_package_targets ORDER)
include("DISCOVER")
if(NOT _selection_capture_owner_test.json)
  message(FATAL_ERROR "inherited capture requirement lost")
endif()
""".replace("DISCOVER", discover)
        for order in ("owner external", "external owner", "owner external other"):
            (self.src / "CMakeLists.txt").write_text(PROJECT + fixture.replace("ORDER", order))
            self.configure("", error="unambiguous platform" if "other" in order else None)

    def edit_after_configure(self, path, content):
        # A configure followed immediately by a write may land on the same
        # filesystem tick as the generated Makefile. Establish a real update
        # without future-dating inputs or manually reconfiguring the project.
        stamp = max(p.stat().st_mtime_ns for p in self.build.iterdir() if p.is_file())
        deadline = time.monotonic() + 2
        path.write_bytes(content)
        while path.stat().st_mtime_ns <= stamp:
            if time.monotonic() > deadline:
                self.fail("cannot advance build input timestamp")
            time.sleep(.01)
            path.touch()

    def test_nested_local_header_invalidates_source_lock(self):
        (self.src / "CMakeLists.txt").write_text(PROJECT.replace("run.cc", "run.cxx"))
        (self.pkg / "run.cxx").write_text('#include "a/rows.h"\nint probe() { return 0; }\n')
        (self.pkg / "a/rows.h").write_text('#pragma once\n#include "../b/rows.h"\n')
        header = self.pkg / "b/rows.h"
        self.configure("")
        self.assertIn(record(header, "private/probe/0/b/rows.h"), self.lock.read_text())
        self.expected.write_bytes(self.lock.read_bytes())
        self.configure("", self.expected)
        self.edit_after_configure(header, b"#pragma once\n// changed\n")
        self.cmake("--build", self.build, error="Provider source lock mismatch")

    def test_unchanged_source_only_lock(self):
        self.configure("")
        self.assertEqual(self.lock.read_text(), self.source_record + "\n")
        original = self.lock.read_bytes()
        self.configure("PRIVATE_HEADERS")
        self.assertEqual(self.lock.read_bytes(), original)

    def test_linked_package_uses_same_inputs_as_real_directory(self):
        self.configure(EXTRA)
        self.expected.write_bytes(self.lock.read_bytes())
        alias = self.src / "external/alias"
        try:
            alias.symlink_to(self.pkg, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"directory symlink unavailable: {exc}")
        linked = PROJECT.replace('ROOT "${pkg}"', 'ROOT "${CMAKE_CURRENT_SOURCE_DIR}/external/alias"')
        (self.src / "CMakeLists.txt").write_text(linked)
        self.configure(EXTRA, self.expected)
        self.cmake("--build", self.build)
        self.assertEqual(self.expected.read_bytes(), self.lock.read_bytes())
        (alias / "a/rows.h").write_bytes(b"// changed through alias\n")
        self.cmake("--build", self.build, error="Provider source lock mismatch")

    def test_paths_and_deduplication(self):
        self.configure(EXTRA)
        lines = [self.source_record]
        for depth, name in [(0, "a/rows.h"), (0, "b/rows.h"),
                            (1, "common/rows.h"), (2, "common/rows.h")]:
            lines.append(record(self.pkg / ("../" * depth + name),
                                f"private/probe/{depth}/{name}"))
        self.assertEqual(self.lock.read_text().splitlines(), sorted(lines))

    def test_included_module_is_also_a_private_input(self):
        module = self.pkg.parent / "common/PinnedKernel.cmake"
        module.write_text("# shared build helper\n")
        with (self.src / "CMakeLists.txt").open("a") as project:
            project.write('include("${CMAKE_CURRENT_SOURCE_DIR}/external/common/PinnedKernel.cmake")\n'
                          'get_property(inputs DIRECTORY PROPERTY CMAKE_CONFIGURE_DEPENDS)\n'
                          'file(WRITE "${CMAKE_BINARY_DIR}/inputs.txt" "${inputs}")\n')
        self.configure("PRIVATE_HEADERS;../common/PinnedKernel.cmake")
        self.cmake("--build", self.build)
        inputs = (self.build / "inputs.txt").read_text().split(";")
        self.assertIn(module.resolve().as_posix(), inputs)
        self.assertIn(record(module, "private/probe/1/common/PinnedKernel.cmake"),
                      self.lock.read_text().splitlines())

    def test_edit_reconfigures_and_rejects_stale_lock(self):
        self.configure(EXTRA)
        self.cmake("--build", self.build)
        self.expected.write_bytes(self.lock.read_bytes())
        self.configure(EXTRA, self.expected)
        header = self.src / "common/rows.h"
        self.edit_after_configure(header, b"#pragma once\n// changed\n")
        self.cmake("--build", self.build, error="Provider source lock mismatch")
        self.assertEqual(self.lock.read_bytes(), self.expected.read_bytes())
        self.configure(EXTRA)
        self.assertNotEqual(self.lock.read_bytes(), self.expected.read_bytes())
        current = self.lock.read_bytes()
        self.edit_after_configure(self.pkg / "a/rows.h", b"// second edit\n")
        self.cmake("--build", self.build)
        self.assertNotEqual(self.lock.read_bytes(), current)

    def test_invalid_headers(self):
        for name in ("missing.h", "a", "a/../b/rows.h", (self.pkg / "a/rows.h").as_posix()):
            self.configure("PRIVATE_HEADERS;" + name, error="PRIVATE_HEADERS expects")


if __name__ == "__main__":
    unittest.main()
