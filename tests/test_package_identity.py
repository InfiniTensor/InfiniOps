"""Independent SDK gates and compile-time source receipts for generated packages."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "testing"), str(ROOT / "tools")]
from aten_marlin_pack.generate import generate as marlin
from aten_routing.generate import generate as routing
from fingerprint_sdk import digest, linked_inputs, mapped, runtime_image, verify_loaded
from package_identity import checksum

PROJECT = '''cmake_minimum_required(VERSION 3.18)
project(IdentityTest LANGUAGES CXX)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_library(infiniops_package_aten_operators INTERFACE)
function(infiniops_add_provider_package)
  cmake_parse_arguments(PKG "" "NAME" "" ${ARGN})
  add_library(infiniops_package_${PKG_NAME} OBJECT EXCLUDE_FROM_ALL dummy.cc)
endfunction()
set(INFINIOPS_ATEN_TORCH "${CMAKE_CURRENT_SOURCE_DIR}")
set(_generated "${CMAKE_CURRENT_BINARY_DIR}")
set(_resolved_package_roots "${CMAKE_CURRENT_SOURCE_DIR}/${PACK}")
include("${_resolved_package_roots}/provider-package.cmake")
include("${SOURCE_ROOT}/cmake/PackageIdentity.cmake")
add_library(image SHARED dummy.cc)
file(WRITE "${_generated}/providers.sha256" "provider lock")
infiniops_bind_package_inputs(image)
file(GENERATE OUTPUT "${_generated}/path-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:image>")
'''


@unittest.skipUnless(shutil.which("cmake") and sys.platform in ("darwin", "linux"),
                     "requires CMake and a supported toolchain")
class PackageIdentity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.build = self.root / "build"
        (self.root / "tools").mkdir()
        shutil.copy(ROOT / "tools/package_identity.py", self.root / "tools")
        (self.root / "dummy.cc").write_text("int example() { return 0; }\n")
        (self.root / "CMakeLists.txt").write_text(PROJECT)
        self.version = "2.7.0+example"

    def configure(self, package, device, version, valid):
        (self.root / "version.py").write_text(f'__version__: str = "{version}"\n' if version else "")
        result = subprocess.run(["cmake", "-S", str(self.root), "-B", str(self.build),
                                 "-DSOURCE_ROOT=" + str(ROOT), "-DPACK=" + package,
                                 "-DINFINIOPS_ATEN_DEVICE=" + device], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if valid:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("ATen package requires nvidia", result.stdout)

    def test_isolated_sdk_and_image(self):
        for name, generate in (("routing", routing), ("marlin", marlin)):
            package = self.root / name
            generate(package, dict(device="nvidia", torch=self.version))
            self.configure(name, "metax", self.version, False)
            self.configure(name, "nvidia", "0.0.0", False)
            self.configure(name, "nvidia", "", False)
            self.configure(name, "nvidia", self.version, True)
        subprocess.run(["cmake", "--build", str(self.build), "--target", "image"], check=True)
        image = Path(next(self.build.glob("path-*.txt")).read_text())
        self.assertEqual(linked_inputs(image)["packages"], [checksum(package)])
        (package / "extra.cc").write_text("int changed;")
        self.assertNotIn(checksum(package), linked_inputs(image)["packages"])

    def test_mapped_runner_checks_identity(self):
        path = (self.root / "libtest.so").resolve()
        path.write_bytes(b"loaded runner")
        stat = path.stat()
        device = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
        row = f"1000-2000 r-xp 00000000 {device} {stat.st_ino} {path}\n"
        for dev in (device, "103:00"):
            loaded = row.replace(device, dev)
            probe = loaded.replace("1000-2000 r-xp", "3000-4000 r--s")
            with patch.object(Path, "read_text", side_effect=[loaded, loaded + probe]):
                self.assertEqual(mapped(path), digest(path))
            for wrong in (probe.replace(dev, "f0:f0"), probe.replace(f" {stat.st_ino} ", " 1 "), ""):
                with patch.object(Path, "read_text", side_effect=[loaded, loaded + wrong]), self.assertRaises(ValueError):
                    mapped(path)
        for wrong in ("", row.replace(str(path), str(path)+" (deleted)"),
                      row.replace(f" {stat.st_ino} ", " 0 "), row + row.replace(str(path), "/other/libtest.so")):
            with patch.object(Path, "read_text", return_value=wrong), self.assertRaises(ValueError):
                mapped(path)

    def test_runtime_image_and_pinned_digest(self):
        row = "1000-2000 r-xp 00000000 70:10 99 /lib/libinfinirt.so.2.1\n"
        with patch.object(Path, "read_text", return_value=row), patch("fingerprint_sdk.mapped") as hashed:
            runtime_image()
            hashed.assert_called_once_with(Path("/lib/libinfinirt.so.2.1"))
        for invalid in ("", row.replace("r-xp", "r--p"), row + row.replace("/lib/", "/other/")):
            with patch.object(Path, "read_text", return_value=invalid), self.assertRaises(ValueError):
                runtime_image()
        with patch("fingerprint_sdk.mapped", return_value="a"*64), \
                patch("fingerprint_sdk.linked_inputs", return_value={"runtime": "b"*64}), \
                patch("fingerprint_sdk.runtime_image", return_value="a"*64), \
                self.assertRaisesRegex(ValueError, "pinned runtime"):
            verify_loaded("sdk", "runner", "cpu", "test")

    def test_missing_or_ambiguous_marker(self):
        image = self.root / "image"
        for data in (b"unqualified", b"InfiniOpsInputsV1:{}\0" * 2):
            image.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "identity"):
                linked_inputs(image)


if __name__ == "__main__":
    unittest.main()
