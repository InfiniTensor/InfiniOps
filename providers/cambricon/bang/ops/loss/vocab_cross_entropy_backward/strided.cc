#include "../../numeric.h"

struct BangVocabCrossEntropyBackward {
  BangArray logits, targets, maximum, inverse, dy, dx;
  int rows, width;
};
void launch_bang_vocab_cross_entropy_backward_strided(BangVocabCrossEntropyBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangVocabCrossEntropyBackward a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int k = read_index(a.targets, r, a.width);
    const int base = r * a.width;
    const float peak = load(a.maximum, r), inv = load(a.inverse, r), dy = load(a.dy, r);
    for (int j = 0; j < a.width; ++j) {
      const float p = expf(load(a.logits, base + j) - peak) * inv;
      store(a.dx, base + j, k < 0 ? NAN : (p - float(j == k)) * dy);
    }
  }
}
} // namespace
void launch_bang_vocab_cross_entropy_backward_strided(BangVocabCrossEntropyBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
namespace {
struct Native final : Numeric<contracts::VocabCrossEntropyBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!floating(a.logits) || a.logits.dtype() == DataType::kFloat32)
      return Support::No("requires reduced-precision logits");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.logits.numel()) return;
    launch_bang_vocab_cross_entropy_backward_strided({array_of(a.logits), array_of(a.targets), array_of(a.row_max),
        array_of(a.inverse_sum), array_of(a.grad_loss), array_of(a.grad_logits),
        int(a.logits.size(0)), int(a.logits.size(1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
