"""Host-only test of the real frozen RMSNorm adapter and its inherited geometry."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "tests/devices/cuda_style_legacy_rms_host"


@unittest.skipUnless((ROOT / "legacy/infini_tensor").is_dir(), "legacy/infini_tensor omitted from source tree")
class LegacyCudaRmsAdapterTest(unittest.TestCase):
    def test_real_wrapper_and_frozen_base(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = {
                ROOT / "legacy/infini_tensor/src/cuda_native.h": "legacy/infini_tensor/src/cuda_native.h",
                ROOT / "legacy/common/cuda_style/tensor_operators.h": "legacy/common/cuda_style/tensor_operators.h",
                ROOT / "legacy/frozen/infiniops-1ca4777/src/base/rms_norm.h": "base/rms_norm.h",
                HOST / "operator.h": "base/operator.h",
                HOST / "tensor.h": "base/tensor.h",
                HOST / "generated.h": "infini/ops/compat/generated.h",
                HOST / "add_submission.h": "providers/common/cuda_style/add/submission.h",
                HOST / "rms_submission.h": "providers/common/cuda_style/rms_norm/submission.h",
            }
            for source, relative in files.items():
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            exe = root / ("test.exe" if os.name == "nt" else "test")
            built = subprocess.run([compiler, "-std=c++17", "-pedantic-errors", "-I", str(root),
                                    str(HOST / "main.cc"), "-o", str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "LEGACY_CUDA_RMS_ADAPTER_HOST_PASSED")


if __name__ == "__main__":
    unittest.main()
