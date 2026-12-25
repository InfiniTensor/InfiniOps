#include "../../numeric.h"

struct BangLayerNorm {
  BangArray input, weight, bias, out, mean, rstd;
  int rows, width;
  float eps;
};
void launch_bang_layer_norm(BangLayerNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void layer_norm(BangLayerNorm a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int base = r * a.width;
    float mean = 0.f, m2 = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float x = load(a.input, base + j);
      const float delta = x - mean;
      mean += delta / (j + 1);
      m2 += delta * (x - mean);
    }
    const float inv = 1.f / sqrtf(m2 / a.width + a.eps);
    store(a.mean, r, mean);
    store(a.rstd, r, inv);
    for (int j = 0; j < a.width; ++j) {
      const float norm = (load(a.input, base + j) - mean) * inv;
      store(a.out, base + j, norm * (a.weight.data ? load(a.weight, j) : 1.f) +
            (a.bias.data ? load(a.bias, j) : 0.f));
    }
  }
}
} // namespace
void launch_bang_layer_norm(BangLayerNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  layer_norm<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/layer_norm_training.h>
namespace {
struct Native final : Numeric<contracts::LayerNormTraining> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!a.input.numel()) return Support::No("BANG requires nonempty normalized rows");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_layer_norm({array_of(a.input), array_of(a.weight), array_of(a.bias), array_of(a.out),
        array_of(a.mean), array_of(a.rstd), int(a.mean.numel()), int(a.input.size(-1)), float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
