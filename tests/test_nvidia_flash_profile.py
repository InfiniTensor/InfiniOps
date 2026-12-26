"""Offline registration checks for the optional native FlashAttention recipes."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native", ROOT / "profiles/native/configure.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class NvidiaFlashProfile(unittest.TestCase):
    def configure(self, *flags):
        with tempfile.TemporaryDirectory() as directory:
            rt = Path(directory)
            (rt / "lib").mkdir()
            (rt / "lib/libinfinirt.so").touch()
            args = ["configure.py", "nvidia", "--rt", directory, "--rt-revision", "a" * 40, *flags]
            with patch.object(sys, "argv", args), patch.object(native.subprocess, "run") as run, \
                    patch.dict(os.environ, CUDA_HOME="/cuda", CUDNN_ROOT="/cudnn"):
                native.main()
            run.assert_called_once()
            options = dict(s[2:].split("=", 1) for s in run.call_args.args[0]
                           if str(s).startswith("-D"))
            self.assertEqual(options["INFINIOPS_ENABLE_LEGACY"], "OFF")
            return options, options["INFINIOPS_PLATFORM_PACKAGES"].split(";")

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
