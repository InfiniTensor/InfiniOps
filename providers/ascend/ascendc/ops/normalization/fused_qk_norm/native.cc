#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_fused_qk_norm(
    GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, int64_t rows, int64_t stride, int64_t nq,
    int64_t nk, int64_t width, int dtype, float eps) {
  using namespace infini_vector;
  Math math;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t h = 0; h < nq + nk; ++h) {
      int64_t start = r * stride + h * width;
      float sum = 0.f;
      for (int64_t j = 0; j < width; ++j) {
        float v = read(qkv, start + j, dtype);
        sum += v * v;
      }
      float inv = 1.f / math.sqrt(sum / float(width) + eps);
      for (int64_t j = 0; j < width; ++j)
        write(qkv, start + j, dtype, read(qkv, start + j, dtype) * inv * read(h < nq ? qw : kw, j, dtype));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/fused_qk_norm.h>
#include "aclrtlaunch_infini_fused_qk_norm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FusedQkNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q_weight.IsContiguous() && a.k_weight.IsContiguous())
        ? Support::Yes() : Support::No("AscendC FusedQkNorm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_fused_qk_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.qkv), ptr(a.q_weight), ptr(a.k_weight), a.qkv.size(0), a.qkv.strides()[0],
        v.num_heads_q, v.num_heads_k, v.head_dim, type(a.qkv), v.eps));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
