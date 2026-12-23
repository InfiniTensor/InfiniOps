import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOST = ROOT / "tests/devices/ascend_add_v2/host"


@unittest.skipUnless((ROOT / "providers/ascend/aclnn/add_v2").is_dir(), "providers/ascend/aclnn/add_v2 omitted from source tree")
class AscendAddExecutionTest(unittest.TestCase):
    def test_real_submission_storage(self):
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("CXX, g++, and clang++ are unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            for directory in ("common", "add_v2", "infini/ops", "aclnnop", "acl"):
                (path / directory).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "providers/ascend/aclnn/add_v2/submission.h", path / "add_v2/submission.h")
            shutil.copyfile(ROOT / "providers/ascend/aclnn/common/status.h", path / "common/status.h")
            (path / "acl/acl.h").write_text("#pragma once\n#define ACL_SUCCESS 0\n")
            (path / "infini/ops/runtime.h").write_text("#pragma once\nnamespace infini::ops::ascend::aclnn { struct Tensor { int dtype() const {return 0;} }; }\n")
            (path / "aclnnop/aclnn_add.h").write_text("""
#pragma once
#include <cstdint>
struct aclTensor {}; struct aclOpExecutor {}; struct aclScalar {};
using aclrtStream = void *;
constexpr int ACL_INT64=1, ACL_FLOAT=2;
inline const void *scalar_address=nullptr;
inline aclScalar scalar; inline aclOpExecutor executor;
inline aclScalar *aclCreateScalar(const void *p,int) {scalar_address=p;return &scalar;}
inline int aclDestroyScalar(aclScalar *) {return 0;}
inline int aclnnAddGetWorkspaceSize(aclTensor *,aclTensor *,aclScalar *,aclTensor *,std::uint64_t *,aclOpExecutor **e) {*e=&executor;return 0;}
inline int aclnnAdd(void *,std::uint64_t,aclOpExecutor *,aclrtStream) {return 0;}
""")
            (path / "test.cc").write_text("""
#include "add_v2/submission.h"
#include <type_traits>
using namespace infini::ops::ascend::aclnn;
struct Workspace {void *buf=nullptr;};
struct Backend {
  struct TensorCache {TensorCache(const Tensor &) {}};
  static bool is_integer(int) {return false;}
  static bool runtime_alive() {return true;}
  static Workspace &workspace(void *,std::uint64_t) {static Workspace w;return w;}
};
using Submission=AddSubmissionFor<Backend>;
static_assert(!std::is_move_constructible<Submission>::value, "scalar storage must stay fixed");
int main() {
  Tensor x; Submission submission(x,x,x,2.5); const void *saved=scalar_address;
  aclTensor t; std::uint64_t size=0; aclOpExecutor *e=nullptr;
  submission.query(&t,&t,&t,&size,&e);
  if (saved != scalar_address || *static_cast<const float *>(saved) != 2.5f || !e) return 1;
  submission.submit(nullptr,size,e);
  return saved == scalar_address ? 0 : 2;
}
""")
            exe = path / ("submission.exe" if os.name == "nt" else "submission")
            build = subprocess.run([compiler, "-std=c++17", "-I", str(path), str(path / "test.cc"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, "Submission compilation failed:\n" + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, "Submission storage check failed:\n" + run.stderr)

    def test_host_protocol(self):
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("CXX, g++, and clang++ are unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            (path / "add_v2").mkdir()
            (path / "common").mkdir()
            shutil.copyfile(ROOT / "providers/ascend/aclnn/add_v2/execution.h", path / "add_v2/execution.h")
            shutil.copyfile(ROOT / "providers/ascend/aclnn/common/descriptor_binding.h", path / "common/descriptor_binding.h")
            shutil.copyfile(HOST / "submission.h", path / "add_v2/submission.h")
            shutil.copyfile(HOST / "test_execution.cc", path / "test_execution.cc")
            executable = path / ("test.exe" if os.name == "nt" else "test")
            compile_result = subprocess.run(
                [compiler, "-std=c++17", "-I", str(path), str(path / "test_execution.cc"), "-o", str(executable)],
                capture_output=True, text=True,
            )
            self.assertEqual(compile_result.returncode, 0, "Compilation failed:\n" + compile_result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, "Host protocol test failed:\n" + result.stdout + result.stderr)
            print(result.stdout, end="")


if __name__ == "__main__":
    unittest.main()


