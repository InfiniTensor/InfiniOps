#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>

#include "torch/ascend/decode_context.hpp"

namespace infini::ops::ascend310p {
namespace op = at_npu::native::custom_ops;
extern "C" uint32_t aclrtlaunch_gemv4(uint32_t, aclrtStream, void *, void *,
                                      void *, int64_t, int64_t, int64_t,
                                      int64_t, int64_t);
void LaunchGemv4(T x, T weight, T y, int blocks, int64_t k, int64_t n, int nt) {
  TORCH_CHECK(
      x.is_contiguous() &&
          !aclrtlaunch_gemv4(blocks, c10_npu::getCurrentNPUStream().stream(),
                             x.data_ptr(), weight.data_ptr(), y.data_ptr(), k,
                             n, nt, 256, 1),
      "batched GEMV failed");
}
}  // namespace infini::ops::ascend310p
