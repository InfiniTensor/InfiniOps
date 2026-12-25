#include "../../numeric.h"

struct BangBatchNorm {
  BangArray input, out, mean, variance, scale, bias;
  int count, spatial;
  float eps, root_eps;
  bool positive_eps;
};
void launch_bang_batch_norm(BangBatchNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void batch_norm(BangBatchNorm a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int c = i / a.spatial % a.input.shape[1];
    const float mean = load(a.mean, c);
    const float var = load(a.variance, c);
    const float scale = a.scale.data ? load(a.scale, c) : 1.f;
    const float bias = a.bias.data ? load(a.bias, c) : 0.f;
    const float delta = load(a.input, i) - mean;
    // Avoid rounding a tiny positive epsilon to zero before the square root.
    const float denominator = var == 0 ? a.root_eps : sqrtf(var + a.eps);
    const float norm = delta == 0 && var >= 0 && a.positive_eps ? 0.f : delta / denominator;
    store(a.out, i, norm * scale + bias);
  }
}
} // namespace
void launch_bang_batch_norm(BangBatchNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  batch_norm<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/batch_norm_inference.h>
namespace {
struct Native final : Numeric<contracts::BatchNormInference> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const int spatial = a.out.numel() / a.out.size(0) / a.out.size(1);
    launch_bang_batch_norm({array_of(a.input), array_of(a.out), array_of(a.mean), array_of(a.variance),
        array_of(a.scale), array_of(a.bias), int(a.out.numel()), spatial, float(v.epsilon),
        float(std::sqrt(v.epsilon)), v.epsilon > 0}, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
