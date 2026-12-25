#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_grouped_dot_rms_gate(
    GM_ADDR key, GM_ADDR val, GM_ADDR hidden, GM_ADDR wk, GM_ADDR wq, GM_ADDR wc,
    GM_ADDR gated, GM_ADDR normed, int64_t tokens, int64_t width, int64_t dim,
    int64_t ks, int64_t vs, float eps, int dtype) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < tokens; ++i) {
    for (int64_t g = 0; g < dim; g += width) {
      int64_t start = i * dim + g;
      float ksum = 0, qsum = 0;
      for (int64_t j = 0; j < width; ++j) {
        float k = read(key, i * ks + g + j, dtype);
        float q = read(hidden, start + j, dtype);
        ksum += k * k;
        qsum += q * q;
      }
      float ki = 1.f / math.sqrt(ksum / float(width) + eps);
      float qi = 1.f / math.sqrt(qsum / float(width) + eps);
      float dot = 0;
      for (int64_t j = 0; j < width; ++j) {
        float k = read(key, i * ks + g + j, dtype) * ki * (1.f + read(wk, g + j, dtype));
        float q = read(hidden, start + j, dtype) * qi * (1.f + read(wq, g + j, dtype));
        dot += rounded(rounded(k, dtype) * rounded(q, dtype), dtype);
      }
      float d = rounded(rounded(dot, dtype) / math.sqrt(float(width)), dtype);
      float magnitude = rounded(math.sqrt(absf(d) < 1e-6f ? 1e-6f : absf(d)), dtype);
      float gate = rounded(math.sigmoid(d < 0 ? -magnitude : d > 0 ? magnitude : 0.f), dtype);
      float sum = 0;
      for (int64_t j = 0; j < width; ++j) {
        float y = rounded(gate * read(val, i * vs + j, dtype), dtype);
        write(gated, start + j, dtype, y);
        sum += y * y;
      }
      float inv = 1.f / math.sqrt(sum / float(width) + eps);
      for (int64_t j = 0; j < width; ++j)
        write(normed, start + j, dtype, read(gated, start + j, dtype) * inv * (1.f + read(wc, g + j, dtype)));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/grouped_dot_rms_gate.h>
#include "aclrtlaunch_infini_grouped_dot_rms_gate.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GroupedDotRmsGate> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC GroupedDotRmsGate requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_grouped_dot_rms_gate(1, static_cast<aclrtStream>(c.stream),
        ptr(a.key), ptr(a.value), ptr(a.hidden), ptr(a.norm_key_w), ptr(a.norm_query_w),
        ptr(a.norm_conv_w), ptr(a.gated), ptr(a.normed), a.hidden.size(0), a.value.size(1),
        a.hidden.size(1), a.key.strides()[0], a.value.strides()[0], v.eps, type(a.hidden)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
