import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/devices/ascend_common/descriptor_host"
SOURCE = ROOT / "providers/ascend/aclnn"

@unittest.skipUnless(all((SOURCE / name).is_dir() for name in ("pointwise", "softmax", "cat", "matmul")),
                     "descriptor test requires the complete ACLNN operation group")
class DescriptorExecutionTest(unittest.TestCase):
    def test_host_protocol(self):
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("CXX, g++, and clang++ are unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            for directory in ("common", "pointwise", "softmax", "cat", "matmul"):
                (path / directory).mkdir()
            for name in ("common/descriptor_execution.h", "common/descriptor_binding.h", "common/status.h", "common/native_backend.h", "pointwise/execution.h", "pointwise/mul_submission.h", "softmax/submission.h", "cat/execution.h", "matmul/submission.h"):
                shutil.copyfile(SOURCE / name, path / name)
            shutil.copyfile(FIXTURE / "launch.h", path / "common/launch.h")
            shutil.copytree(FIXTURE / "aclnnop", path / "aclnnop")
            for directory in ("acl", "aclnn", "infini/ops"):
                (path / directory).mkdir(parents=True, exist_ok=True)
            (path / "acl/acl.h").write_text("#pragma once\n#define ACL_SUCCESS 0\n")
            for name in ("aclnn/aclnn_base.h", "aclnn/acl_meta.h", "infini/ops/runtime.h"):
                (path / name).write_text("#pragma once\n#include \"common/launch.h\"\n")
            shutil.copyfile(FIXTURE / "test_execution.cc", path / "test_execution.cc")
            exe = path / ("test.exe" if os.name == "nt" else "test")
            build = subprocess.run([compiler, "-std=c++17", "-I", str(path), str(path / "test_execution.cc"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, "Compilation failed:\n" + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, "Host protocol failed:\n" + run.stdout + run.stderr)
            print(run.stdout, end="")

if __name__ == "__main__":
    unittest.main()



