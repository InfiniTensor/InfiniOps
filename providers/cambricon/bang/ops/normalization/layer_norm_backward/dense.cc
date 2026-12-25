#include "../../numeric.h"

struct BangLayerGrad {
  BangArray input, dy, weight, mean, rstd, dx, dw, db;
  int rows, width;
};
void launch_bang_layer_grad(BangLayerGrad, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void layer_grad(BangLayerGrad a) {
  // Independent row and column reductions need no atomics or temporary workspace.
  if (a.dx.data) {
    for (int r = taskId; r < a.rows; r += taskDim) {
      const int base = r * a.width;
      const float mean = load(a.mean, r), inv = load(a.rstd, r);
      float sum = 0.f, weighted = 0.f;
      for (int j = 0; j < a.width; ++j) {
        const float g = load(a.dy, base + j) * (a.weight.data ? load(a.weight, j) : 1.f);
        sum += g;
        weighted += g * ((load(a.input, base + j) - mean) * inv);
      }
      for (int j = 0; j < a.width; ++j) {
        const float g = load(a.dy, base + j) * (a.weight.data ? load(a.weight, j) : 1.f);
        const float norm = (load(a.input, base + j) - mean) * inv;
        store(a.dx, base + j, inv * (g - (sum + norm * weighted) / a.width));
      }
    }
  }
  if (a.dw.data || a.db.data) {
    for (int j = taskId; j < a.width; j += taskDim) {
      float dw = 0.f, db = 0.f;
      for (int r = 0; r < a.rows; ++r) {
        const int i = r * a.width + j;
        if (a.dw.data) dw += load(a.dy, i) * ((load(a.input, i) - load(a.mean, r)) * load(a.rstd, r));
        db += load(a.dy, i);
      }
      if (a.dw.data) store(a.dw, j, dw);
      if (a.db.data) store(a.db, j, db);
    }
  }
}
} // namespace
void launch_bang_layer_grad(BangLayerGrad a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  layer_grad<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/layer_norm_backward.h>
namespace {
struct Native final : Numeric<contracts::LayerNormBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!a.input.numel()) return Support::No("BANG requires nonempty normalized rows");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_layer_grad({array_of(a.input), array_of(a.grad_out), array_of(a.weight), array_of(a.mean),
        array_of(a.rstd), array_of(a.grad_input), array_of(a.grad_weight), array_of(a.grad_bias),
        int(a.mean.numel()), int(a.input.size(-1))}, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
