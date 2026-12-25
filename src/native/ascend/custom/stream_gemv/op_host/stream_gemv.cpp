#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>

#include <torch_npu/csrc/aten/common/from_blob.h>

#include "data_type.h"
#include "tensor.h"
#include "torch/ascend/decode_context.hpp"

namespace infini::ops::ascend310p {
namespace op = at_npu::native::custom_ops;
extern "C" uint32_t aclrtlaunch_stream_gemv(uint32_t, aclrtStream, void *,
                                            void *, void *, int64_t, int64_t,
                                            int64_t, int64_t, int64_t, int64_t,
                                            int64_t);
static T project_out(T x, T w, bool split_output, T output) {
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3,
              "projection expects a matrix or padded attention");
  TORCH_CHECK(w.dim() == 2, "projection weight must be a matrix");
  const auto cols = w.size(0), k = w.size(1), batch = x.size(0);
  const bool padded = x.dim() == 3;
  if (padded) {
    TORCH_CHECK(plan == SmallBatch && (batch == 1 || batch == 4) && k == 2560 &&
                    cols == 2560,
                "unexpected paged attention projection");
    CheckTensor(x, at::kHalf, {batch, 40, 96}, "attention input");
  } else {
    TORCH_CHECK(x.size(1) == k, "projection K mismatch");
  }
  if (plan != SmallBatch) return at::mm(x, w.t());
  TORCH_CHECK(x.device() == npu && w.device() == npu &&
                  x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf,
              "small projection requires FP16 on NPU 0");
  const bool four = batch == 4;
  const int64_t n = cols == 73448 ? 73472 : cols;
  if ((four || batch == 1) && n > 0 && n <= 73472 && n % 32 == 0 && k >= 256 &&
      k <= 6400 && k % 256 == 0 && x.is_contiguous() && w.is_contiguous()) {
    int nt = n % 64 == 0 ? 64 : 32;
    int kt = 256, blocks = 16, depth = 4;
    if (n == 12800) {
      nt = four ? 64 : 16;
      kt = four ? 256 : 512;
      depth = four ? 4 : 6;
      blocks = four ? 32 : 24;
    } else if (n == 73472) {
      nt = four ? 64 : 128;
      depth = four ? 6 : 3;
    } else if (k == 256) {
      blocks = 8;
    } else {
      nt = k == 6400 && !four ? 64 : 32;
      blocks = 32;
    }
    if (n % nt || k % kt) return at::mm(x, w.t());
    T weight = PackTiles(w, batch, n, k, nt, kt);
    T y = output.defined() && cols == n ? output : at::empty({x.size(0), n}, x.options());
    if (!(four && k == 256)) {
      TORCH_CHECK(
          x.is_contiguous() &&
              !aclrtlaunch_stream_gemv(
                  blocks, c10_npu::getCurrentNPUStream().stream(), x.data_ptr(),
                  weight.data_ptr(), y.data_ptr(), k, n, nt, kt, depth,
                  x.size(0), padded ? 1 : (split_output ? 2 : 0)),
          "streaming GEMV failed");
      return y.narrow(1, 0, cols).contiguous();
    }
    LaunchGemv4(x, weight, y, blocks, k, n, nt);
    return y.narrow(1, 0, cols).contiguous();
  }
  TORCH_CHECK(!padded && !split_output,
              "unsupported special projection layout");
  return at::mm(x, w.t());
}
T project(T x, T w, bool split_output) {
  return project_out(x, w, split_output, {});
}
T gemm(T x, T w) { return project(x, w, false); }
}  // namespace infini::ops::ascend310p

namespace infini::ops::ascend {
namespace {
at::Tensor BorrowMatrix(Tensor t) {
  const auto m = static_cast<int64_t>(t.size(0));
  const auto k = static_cast<int64_t>(t.size(1));
  auto options = at::device(ascend310p::npu).dtype(at::kHalf);
  return at_npu::native::from_blob(t.data(), {m, k}, {k, 1}, 0, options,
                                   options.device());
}
}  // namespace

// Only pack explicitly owned parameters. Mutable or unrelated tensors use ACLNN.
bool TryPackedLinear(Tensor x, Tensor w, Tensor out, void* stream) {
  using namespace ascend310p;
  if (x.ndim() != 2 || w.ndim() != 2 || out.ndim() != 2 ||
      !IsModelWeight(w.data(), w.size(0), w.size(1)) ||
      stream != c10_npu::getCurrentNPUStream().stream() ||
      x.device().index() != 0 || x.device() != w.device() ||
      x.device() != out.device() || !x.IsContiguous() ||
      !w.IsContiguous() || !out.IsContiguous() ||
      x.dtype() != DataType::kFloat16 || w.dtype() != x.dtype() ||
      out.dtype() != x.dtype() || !x.size(0) ||
      x.size(1) != w.size(1) || x.size(1) < 256 || x.size(1) > 6400 ||
      x.size(1) % 256 || !w.size(0) || w.size(0) > 73472 ||
      (w.size(0) != 73448 && w.size(0) % 32) ||
      out.size(0) != x.size(0) || out.size(1) != w.size(0)) return false;
  auto dst = BorrowMatrix(out);
  if (plan != SmallBatch) {
    at::mm_out(dst, BorrowMatrix(x), PreparedNz(BorrowMatrix(w)).t());
    return true;
  }
  if (x.size(0) != 1 && x.size(0) != 4) return false;
  auto result = project_out(BorrowMatrix(x), BorrowMatrix(w), false, dst);
  if (result.data_ptr() != dst.data_ptr()) dst.copy_(result);
  return true;
}
}  // namespace infini::ops::ascend
