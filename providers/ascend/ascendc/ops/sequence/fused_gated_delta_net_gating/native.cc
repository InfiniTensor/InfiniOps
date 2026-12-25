#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_fused_gated_delta_net_gating(
    GM_ADDR al, GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR g, GM_ADDR out, int64_t batch,
    int64_t tokens, int64_t heads, float beta, float threshold, int dtype, int64_t als, int64_t bs,
    int64_t x0, int64_t x1, int64_t x2,
    int64_t y0, int64_t y1, int64_t y2,
    int64_t u0, int64_t u1, int64_t u2,
    int64_t v0, int64_t v1, int64_t v2) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < batch; ++i) {
    for (int64_t j = 0; j < tokens; ++j) {
      for (int64_t h = 0; h < heads; ++h) {
        float z = read(a, i*x0 + j*x1 + h*x2, dtype) + read(bias, h*bs, dtype);
        float t = beta * z;
        float soft = t > threshold ? z : (t > 0 ? t + math.log(1.f + math.exp(-t)) :
                     t < -10.f ? math.exp(t) : math.log(1.f + math.exp(t))) / beta;
        put<float>(g, i*u0 + j*u1 + h*u2, -math.exp(read(al, h*als, dtype)) * soft);
        put<float>(out, i*v0 + j*v1 + h*v2, math.sigmoid(read(b, i*y0 + j*y1 + h*y2, dtype)));
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>
#include "aclrtlaunch_infini_fused_gated_delta_net_gating.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FusedGatedDeltaNetGating> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC FusedGatedDeltaNetGating requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_fused_gated_delta_net_gating(1, static_cast<aclrtStream>(c.stream),
        ptr(a.a_log), ptr(a.a), ptr(a.b), ptr(a.dt_bias), ptr(a.g), ptr(a.beta_output),
        a.a.size(0), a.a.size(1), a.a.size(2), v.beta, v.threshold, type(a.a),
        a.a_log.strides()[0], a.dt_bias.strides()[0],
        a.a.strides()[0], a.a.strides()[1], a.a.strides()[2],
        a.b.strides()[0], a.b.strides()[1], a.b.strides()[2],
        a.g.strides()[0], a.g.strides()[1], a.g.strides()[2],
        a.beta_output.strides()[0], a.beta_output.strides()[1], a.beta_output.strides()[2]));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
