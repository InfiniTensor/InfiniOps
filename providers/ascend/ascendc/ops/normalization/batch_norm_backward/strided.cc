#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_batch_norm_backward(
    GM_ADDR grad, GM_ADDR x, GM_ADDR means, GM_ADDR invstd, GM_ADDR weight,
    GM_ADDR dx, GM_ADDR dw, GM_ADDR db, int64_t batch, int64_t channels,
    int64_t height, int64_t width, int64_t x0, int64_t x1, int64_t x2, int64_t x3,
    int64_t g0, int64_t g1, int64_t g2, int64_t g3,
    int64_t y0, int64_t y1, int64_t y2, int64_t y3, int64_t ms, int64_t is,
    int64_t ws, int64_t dws, int64_t dbs) {
  using namespace infini_vector;
  float count = float(batch * height * width);
  for (int64_t c = 0; c < channels; ++c) {
    float mean = get<float>(means, c * ms), inv = get<float>(invstd, c * is);
    float bias_grad = 0.f, weight_grad = 0.f;
    for (int64_t n = 0; n < batch; ++n)
      for (int64_t h = 0; h < height; ++h)
        for (int64_t w = 0; w < width; ++w) {
          float dy = get<float>(grad, n*g0 + c*g1 + h*g2 + w*g3);
          float norm = (get<float>(x, n*x0 + c*x1 + h*x2 + w*x3) - mean) * inv;
          bias_grad += dy;
          weight_grad += dy * norm;
        }
    if (db) put<float>(db, c * dbs, bias_grad);
    if (dw) put<float>(dw, c * dws, weight_grad);
    if (!dx) continue;
    float factor = (weight ? get<float>(weight, c * ws) : 1.f) * inv;
    for (int64_t n = 0; n < batch; ++n)
      for (int64_t h = 0; h < height; ++h)
        for (int64_t w = 0; w < width; ++w) {
          float dy = get<float>(grad, n*g0 + c*g1 + h*g2 + w*g3);
          float norm = (get<float>(x, n*x0 + c*x1 + h*x2 + w*x3) - mean) * inv;
          float result = factor * (dy - (bias_grad + norm * weight_grad) / count);
          put<float>(dx, n*y0 + c*y1 + h*y2 + w*y3, result);
        }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/batch_norm_backward.h>
#include "aclrtlaunch_infini_batch_norm_backward.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::BatchNormBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (!dense(a.input) || !dense(a.grad_out) ||
                        !dense(a.saved_mean) || !dense(a.saved_invstd) ||
                        (a.weight && !dense(*a.weight)) || (a.grad_input && !dense(*a.grad_input)) ||
                        (a.grad_weight && !dense(*a.grad_weight)) || (a.grad_bias && !dense(*a.grad_bias)))
        ? Support::Yes() : Support::No("AscendC BatchNormBackward requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto &x = a.input.strides();
    const auto &g = a.grad_out.strides();
    const auto &y = a.grad_input ? a.grad_input->strides() : x;
    check(aclrtlaunch_infini_batch_norm_backward(1, static_cast<aclrtStream>(c.stream),
        ptr(a.grad_out), ptr(a.input), ptr(a.saved_mean), ptr(a.saved_invstd),
        a.weight ? ptr(*a.weight) : nullptr, a.grad_input ? ptr(*a.grad_input) : nullptr,
        a.grad_weight ? ptr(*a.grad_weight) : nullptr, a.grad_bias ? ptr(*a.grad_bias) : nullptr,
        a.input.size(0), a.input.size(1), a.input.size(2), a.input.size(3),
        x[0], x[1], x[2], x[3], g[0], g[1], g[2], g[3], y[0], y[1], y[2], y[3],
        a.saved_mean.strides()[0], a.saved_invstd.strides()[0], a.weight ? a.weight->strides()[0] : 0,
        a.grad_weight ? a.grad_weight->strides()[0] : 0, a.grad_bias ? a.grad_bias->strides()[0] : 0));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
