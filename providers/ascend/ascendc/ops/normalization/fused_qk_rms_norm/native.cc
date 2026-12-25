#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_fused_qk_rms_norm(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, int64_t rows, int64_t heads, int64_t width,
    int64_t stride0, int64_t stride1, int64_t out0, int64_t out1, int dtype, float eps) {
  using namespace infini_vector;
  Math math;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t h = 0; h < heads; ++h) {
      int64_t start = r * stride0 + h * stride1;
      float sum = 0.f;
      for (int64_t j = 0; j < width; ++j) {
        float v = read(x, start + j, dtype);
        sum += v * v;
      }
      float inv = 1.f / math.sqrt(sum / float(width) + eps);
      for (int64_t j = 0; j < width; ++j)
        write(y, r * out0 + h * out1 + j, dtype, read(x, start + j, dtype) * inv * read(w, j, dtype));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/fused_qk_rms_norm.h>
#include "aclrtlaunch_infini_fused_qk_rms_norm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FusedQkRmsNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q_weight.IsContiguous() && a.kv_weight.IsContiguous())
        ? Support::Yes() : Support::No("AscendC FusedQkRmsNorm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_fused_qk_rms_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.q_weight), ptr(a.q_output), a.q.size(0), a.q.size(1), a.q.size(2),
        a.q.strides()[0], a.q.strides()[1], a.q_output.strides()[0], a.q_output.strides()[1],
        type(a.q), v.eps));
    check(aclrtlaunch_infini_fused_qk_rms_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.kv), ptr(a.kv_weight), ptr(a.kv_output), a.kv.size(0), a.kv.size(1), a.kv.size(2),
        a.kv.strides()[0], a.kv.strides()[1], a.kv_output.strides()[0], a.kv_output.strides()[1],
        type(a.kv), v.eps));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
