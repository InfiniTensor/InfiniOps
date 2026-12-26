"""Offline registration checks for the optional native FlashAttention recipes."""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native", ROOT / "profiles/native/configure.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
FLASH = ROOT / "providers/nvidia/flashattention"


class NvidiaFlashProfile(unittest.TestCase):
    def configure(self, *flags, archives=(), patch_program="/usr/bin/patch"):
        with tempfile.TemporaryDirectory() as directory:
            rt = Path(directory)
            (rt / "lib").mkdir()
            (rt / "lib/libinfinirt.so").touch()
            for filename in archives:
                (rt / filename).touch()
            args = ["configure.py", "nvidia", "--rt", directory, "--inputs", directory,
                    "--rt-revision", "a" * 40, *flags]
            with patch.object(sys, "argv", args), patch.object(native.subprocess, "run") as run, \
                    patch.object(native.shutil, "which", return_value=patch_program), \
                    patch.dict(os.environ, CUDA_HOME="/cuda", CUDNN_ROOT="/cudnn"):
                native.main()
            run.assert_called_once()
            options = dict(s[2:].split("=", 1) for s in run.call_args.args[0]
                           if str(s).startswith("-D"))
            self.assertEqual(options["INFINIOPS_ENABLE_LEGACY"], "OFF")
            if options.get("INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR"):
                self.assertEqual(options["INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR"], str(rt.resolve()))
            return options, options["INFINIOPS_PLATFORM_PACKAGES"].split(";")

    def test_offline_full_profile_auto_selects_paired_training(self):
        both = ("flash.tgz", "cutlass.tgz")
        auto, packages = self.configure("--full-native", archives=both)
        explicit, selected = self.configure("--full-native", "--with-flash-backward", archives=both)
        self.assertEqual(packages, selected)
        self.assertIn("nvidia/flashattention/attention", packages)
        for cfg in (auto, explicit):
            self.assertTrue(cfg["INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR"])
            self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING"], "ON")
            self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION"], "OFF")
            self.assertIn("96", cfg["INFINIOPS_NVIDIA_FLASH_HEAD_BINS"].split(";"))
            self.assertIn("bf16", cfg["INFINIOPS_NVIDIA_FLASH_DTYPES"].split(";"))

    def test_local_archives_respect_explicit_choices_and_missing_inputs(self):
        both = ("flash.tgz", "cutlass.tgz")
        for cfg, packages in (
                self.configure(archives=both),
                self.configure("--full-native", "--without-flash-attention", archives=both),
                self.configure("--full-native", archives=both, patch_program=None),
                self.configure("--full-native", archives=both[:1]),
                self.configure("--full-native", archives=both[1:])):
            self.assertNotIn("nvidia/flashattention/attention", packages)
            self.assertEqual(cfg["FETCHCONTENT_FULLY_DISCONNECTED"], "ON")
        cfg, _ = self.configure("--full-native", "--with-flash-attention", archives=both)
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING"], "OFF")
        for flag in ("--with-flash-attention", "--with-flash-backward"):
            with self.assertRaises(SystemExit):
                self.configure("--without-flash-attention", flag, archives=both)
        with self.assertRaises(SystemExit):
            self.configure("--full-native", "--flash-head-bins", "64", archives=both)

    def test_local_archive_pins_match_the_shared_module(self):
        pattern = r"URL_HASH SHA256=([0-9a-f]{64})"
        pinned = re.findall(pattern, (FLASH / "cmake/FlashAttentionSource.cmake").read_text())
        self.assertEqual(len(pinned), 2)
        self.assertEqual(pinned, re.findall(pattern, (FLASH / "attention/LocalArchives.cmake").read_text()))

    def test_corrupt_local_archives_fail_before_extraction(self):
        cmake = os.environ.get("INFINIOPS_TEST_CMAKE") or shutil.which("cmake")
        if not cmake:
            self.skipTest("requires CMake")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "flash.tgz").write_bytes(b"corrupt")
            (root / "cutlass.tgz").write_bytes(b"corrupt")
            # Keep this test offline even if declaration order regresses.
            shutil.copyfile(FLASH / "attention/LocalArchives.cmake", root / "LocalArchives.cmake")
            module = (FLASH / "cmake/FlashAttentionSource.cmake").read_text()
            (root / "Shared.cmake").write_text(re.sub(r'https://[^"]+', 'no-download.tgz', module))
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\nproject(CheckInputs NONE)\n"
                'set(INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR "${CMAKE_SOURCE_DIR}")\n'
                'include(LocalArchives.cmake)\ninclude(Shared.cmake)\n')
            result = subprocess.run([cmake, "-S", directory, "-B", str(root / "build")],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("flash.tgz", result.stdout + result.stderr)
            self.assertIn("SHA256", result.stdout + result.stderr)

    def test_full_training_replaces_only_three_primaries(self):
        original, packages = self.configure("--full-native")
        self.assertEqual(original["INFINIOPS_DISCOVER_PLATFORM"], "nvidia")
        self.assertNotIn("nvidia/flashattention/attention", packages)
        cfg, selected = self.configure("--full-native", "--with-flash-backward",
                                       "--flash-head-bins", "96", "128", "--flash-dtypes", "bf16")
        self.assertEqual(cfg["INFINIOPS_DISCOVER_PLATFORM"], "")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION"], "ON")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_HEAD_BINS"], "96;128")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_DTYPES"], "bf16")
        providers = ROOT / "providers"
        leaves = {p.relative_to(providers).as_posix() for p in providers.glob("nvidia/*/ops/*/*/*")
                  if p.suffix in {".cc", ".cxx", ".cu", ".cpp"} and
                  (p.parents[2] / "provider-package.cmake").is_file()}
        for op in ("attention_with_kv_cache", "flash_attn_varlen_func", "flash_attn_varlen_backward"):
            leaves.remove(f"nvidia/cuda/ops/attention/{op}/native.cu")
        self.assertEqual(selected, packages + ["nvidia/flashattention/attention"] + sorted(leaves))

    def test_inference_keeps_backward_and_kv_domain(self):
        cfg, selected = self.configure("--with-flash-attention")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING"], "OFF")
        self.assertIn("nvidia/cuda/ops/attention/attention_with_kv_cache/paged.cu", selected)
        self.assertIn("nvidia/cuda/ops/attention/flash_attn_varlen_backward/native.cu", selected)
        self.assertIn("nvidia/cuda/fused_add_rms_norm", selected)
        self.assertNotIn("nvidia/cuda/ops/normalization/fused_add_rms_norm/strided.cu", selected)
        self.assertNotIn("nvidia/cuda/ops/attention/flash_attn_varlen_func/native.cu", selected)
        self.assertNotIn("nvidia/cuda/ops/attention/attention_with_kv_cache/native.cu", selected)

    def test_no_implicit_training_restriction(self):
        cfg, _ = self.configure("--with-flash-backward")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION"], "OFF")
        self.assertEqual(cfg["INFINIOPS_NVIDIA_FLASH_HEAD_BINS"], "32;64;96;128;192;256")


if __name__ == "__main__":
    unittest.main()
