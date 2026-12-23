"""Exercise actual triangular control flow with injected CANN failures on a host."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class TriangularFailures(unittest.TestCase):
    def test_ownership_and_no_retry(self):
        source = Path(__file__).resolve().parents[2] / "providers/ascend/aclnn/triangular/execution.h"
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not source.is_file() or not compiler:
            self.skipTest("requires the Ascend source package and a C++17 compiler")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("common", "triangular", "aclnnop"):
                (root / folder).mkdir()
            shutil.copyfile(source, root / "triangular/execution.h")
            (root / "common/launch.h").touch()
            for name in ("tril", "triu"):
                (root / f"aclnnop/aclnn_{name}.h").touch()
            (root / "test.cc").write_text(PROBE, encoding="ascii")
            program = root / "test.exe"
            subprocess.run([compiler, "-std=c++17", "-DNDEBUG", "-I", tmp,
                            str(root / "test.cc"), "-o", str(program)], check=True)
            subprocess.run([program], check=True)


PROBE = r"""
#include <cstdint>
#include <stdexcept>
struct Tensor { const void *data() const { return this; } };
struct aclTensor {} descriptors[2];
struct aclOpExecutor {} op;
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0, ACL_MEM_MALLOC_NORMAL_ONLY = 0;
enum Mode { Good, Descriptor, Query, Allocation, Submission, Drain, Lost };
Mode failure;
int made, live, submitted, pending, executors, workspace;
void require(bool ok) { if (!ok) throw std::logic_error("lifetime invariant"); }
void check(int rc, const char *) { if (rc) throw std::runtime_error("injected"); }
aclTensor *BuildAclTensor(const Tensor &) {
  if (failure == Descriptor && made) return nullptr;
  ++live;
  return &descriptors[made++];
}
int aclDestroyTensor(aclTensor *) { require(!pending); --live; return 0; }
int aclDestroyAclOpExecutor(aclOpExecutor *) { --executors; return 0; }
int aclrtMalloc(void **ptr, std::uint64_t, int) {
  if (failure == Allocation) return 1;
  *ptr = &workspace;
  ++workspace;
  return 0;
}
int aclrtFree(void *) { require(!pending); --workspace; return 0; }
int query(aclTensor *, std::int64_t, aclTensor *, std::uint64_t *n, aclOpExecutor **p) {
  ++executors;
  *p = &op;
  *n = 16;
  return failure == Query;
}
int inplace(aclTensor *a, std::int64_t d, std::uint64_t *n, aclOpExecutor **p) {
  return query(a, d, a, n, p);
}
int run(void *, std::uint64_t, aclOpExecutor *, void *) {
  ++submitted;
  ++pending;
  --executors;
  return failure == Submission;
}
int aclrtSynchronizeStream(void *) {
  if (failure >= Drain) return 1;
  pending = 0;
  return 0;
}
int aclrtSynchronizeDevice() {
  if (failure == Lost) return 1;
  pending = 0;
  return 0;
}
constexpr auto aclnnTrilGetWorkspaceSize=query, aclnnTriuGetWorkspaceSize=query;
constexpr auto &aclnnInplaceTriuGetWorkspaceSize=inplace, &aclnnInplaceTrilGetWorkspaceSize=inplace;
constexpr auto aclnnTril=run, aclnnTriu=run, aclnnInplaceTril=run, aclnnInplaceTriu=run;
#include "triangular/execution.h"
int main() {
  using infini::ops::ascend::aclnn::submit_triangular;
  Tensor a, b;
  for (auto mode : {Good, Descriptor, Query, Allocation, Submission, Drain, Lost}) {
    made = submitted = 0;
    failure = mode;
    bool poisoned = false, rejected = false;
    try { submit_triangular<false>(nullptr, a, 0, b, poisoned); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected == (mode != Good) && poisoned == (mode >= Drain));
    require(!executors && submitted == (mode == Good || mode >= Submission));
    if (poisoned) {
      try { submit_triangular<false>(nullptr, a, 0, b, poisoned); return 2; }
      catch (const std::runtime_error &) {}
      require(submitted == 1 && made == 2);
    }
    require(mode == Lost ? (pending && live == 2 && workspace == 1)
                         : (!live && !workspace && !pending));
  }
}
"""
