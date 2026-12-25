#include "../../numeric.h"

struct BangLayerNorm {
  BangArray input, weight, bias, out;
  int rows, width;
  float eps;
};
void launch_bang_layer_norm_strided(BangLayerNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangLayerNorm a) {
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
    for (int j = 0; j < a.width; ++j) {
      const float x = (load(a.input, base + j) - mean) * inv;
      store(a.out, base + j, x * load(a.weight, j) + (a.bias.data ? load(a.bias, j) : 0.f));
    }
  }
}
} // namespace
void launch_bang_layer_norm_strided(BangLayerNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/layer_norm.h>
namespace {
struct Native final : Numeric<contracts::LayerNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const int width = a.input.size(-1);
    launch_bang_layer_norm_strided({array_of(a.input), array_of(a.weight), array_of(a.bias), array_of(a.out),
        int(a.out.numel()) / width, width, float(v.eps)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
