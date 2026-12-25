#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>

#include "data_type.h"
#include "tensor.h"
#include "torch/ascend/decode_context.hpp"

namespace infini::ops::ascend310p {
namespace op = at_npu::native::custom_ops;
T rms(T x, T w) { return std::get<0>(op::npu_rms_norm(x, w, 1.e-6)); }
extern "C" uint32_t aclrtlaunch_decode_norm(uint32_t, aclrtStream, void *,
                                            void *, void *, void *, void *,
                                            int64_t, int64_t);
std::vector<T> project_joint(T input, T joint, T qa, T ka) {
  if (plan == SmallBatch) {
    TORCH_CHECK(input.dim() == 2 && (input.size(0) == 1 || input.size(0) == 4),
                "joint projection expects BS1 or BS4");
    CheckTensor(input, at::kHalf, {input.size(0), 2560}, "joint input");
    CheckTensor(joint, at::kHalf, {1056, 2560}, "joint weight");
    CheckTensor(qa, at::kHalf, {768}, "Q norm");
    CheckTensor(ka, at::kHalf, {256}, "K norm");
  }
  const bool split = plan == SmallBatch && input.size(0) == 4;
  T x = project(input, joint, split);
  if (plan == SmallBatch && x.size(0) == 1) {
    int b = x.size(0);
    T q = at::empty({b, 768}, x.options()),
      k = at::empty({b, 256}, x.options());
    TORCH_CHECK(
        x.is_contiguous() && x.size(1) == 1056 &&
            !aclrtlaunch_decode_norm(std::min(b * 2, 8),
                                     c10_npu::getCurrentNPUStream().stream(),
                                     x.data_ptr(), qa.data_ptr(), ka.data_ptr(),
                                     q.data_ptr(), k.data_ptr(), b, 0),
        "joint norm");
    return {q, k, x.narrow(1, 1024, 32)};
  }
  if (split) {
    auto flat = x.view({-1});
    return {rms(flat.narrow(0, 0, 3072).view({4, 768}), qa),
            rms(flat.narrow(0, 3072, 1024).view({4, 256}), ka),
            flat.narrow(0, 4096, 128).view({4, 32})};
  }
  auto z = x.split_with_sizes({768, 256, 32}, -1);
  z[0] = z[0].contiguous();
  z[1] = z[1].contiguous();
  return {rms(z[0], qa), rms(z[1], ka), z[2]};
}
T residual_rms(T x, T &res, T w) {
  if (plan == SmallBatch) {
    TORCH_CHECK(x.dim() == 2, "residual input must be a matrix");
    CheckTensor(x, at::kHalf, {x.size(0), 2560}, "residual input");
    CheckTensor(w, at::kHalf, {2560}, "residual norm");
    if (res.defined()) CheckTensor(res, at::kHalf, x.sizes(), "residual");
  }
  if (!res.defined()) {
    res = x;
    return std::get<0>(op::npu_rms_norm(x, w, 1.e-5));
  }
  if (plan == SmallBatch && x.size(0) == 1) {
    int b = x.size(0);
    T y = at::empty_like(x), next = at::empty_like(x);
    TORCH_CHECK(x.is_contiguous() && res.is_contiguous() && x.size(1) == 2560 &&
                    !aclrtlaunch_decode_norm(
                        std::min(b, 8), c10_npu::getCurrentNPUStream().stream(),
                        x.data_ptr(), w.data_ptr(), res.data_ptr(),
                        y.data_ptr(), next.data_ptr(), b, 1),
                "residual norm");
    res = next;
    return y;
  }
  auto result = op::npu_add_rms_norm(x, res, w, 1.e-5);
  res = std::get<2>(result);
  return std::get<0>(result);
}
}  // namespace infini::ops::ascend310p

namespace infini::ops::ascend {
bool TryResidualNorm(Tensor x, Tensor residual, Tensor weight, float eps,
                     void* stream) {
  if (!ascend310p::IsModelWeight(weight.data(), weight.numel(), 0) ||
      eps != 1.e-5f ||
      x.dtype() != DataType::kFloat16 || weight.dtype() != x.dtype() ||
      residual.dtype() != x.dtype() || weight.numel() != 2560 ||
      x.numel() != 2560 || x.size(-1) != 2560 ||
      !x.IsContiguous() || !residual.IsContiguous() || !weight.IsContiguous() ||
      x.data() == residual.data()) return false;
  // Each row is fully loaded into UB before either in-place store.
  TORCH_CHECK(!ascend310p::aclrtlaunch_decode_norm(
                  1, static_cast<aclrtStream>(stream), x.data(), weight.data(),
                  residual.data(), x.data(), residual.data(), 1, 1),
              "residual normalization failed");
  return true;
}
}  // namespace infini::ops::ascend
