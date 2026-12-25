#include "../../numeric.h"

struct BangBatchNormBackward {
  BangArray dy, input, mean, invstd, weight, dx, dw, db;
  int channels, spatial, samples;
};
void launch_bang_batch_norm_backward_strided(BangBatchNormBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void batch_norm_backward(BangBatchNormBackward a) {
  for (int c = taskId; c < a.channels; c += taskDim) {
    // saved_invstd already includes epsilon from the forward pass.
    const float mean = load(a.mean, c), inv = load(a.invstd, c);
    float sum = 0, dot = 0;
    for (int i = 0; i < a.samples; ++i) {
      const int row = (i/a.spatial*a.channels+c)*a.spatial+i%a.spatial;
      const float dy = load(a.dy, row);
      sum += dy;
      dot += dy*(load(a.input, row)-mean);
    }
    if (a.db.data) store(a.db, c, sum);
    if (a.dw.data) store(a.dw, c, dot*inv);
    if (!a.dx.data) continue;
    const float scale = inv*(a.weight.data ? load(a.weight, c) : 1.f);
    const float adjust = (dot*inv*inv)/a.samples;
    for (int i = 0; i < a.samples; ++i) {
      const int row = (i/a.spatial*a.channels+c)*a.spatial+i%a.spatial;
      const float dx = load(a.dy, row)-sum/a.samples-(load(a.input, row)-mean)*adjust;
      store(a.dx, row, scale*dx);
    }
  }
}
} // namespace
void launch_bang_batch_norm_backward_strided(BangBatchNormBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  batch_norm_backward<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/batch_norm_backward.h>
namespace {
struct Native final : Numeric<contracts::BatchNormBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    const int channels = int(a.input.size(1));
    launch_bang_batch_norm_backward_strided({
        array_of(a.grad_out), array_of(a.input), array_of(a.saved_mean), array_of(a.saved_invstd),
        array_of(a.weight), array_of(a.grad_input), array_of(a.grad_weight), array_of(a.grad_bias),
        channels, int(a.input.size(2)*a.input.size(3)), int(a.input.numel()/channels)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
