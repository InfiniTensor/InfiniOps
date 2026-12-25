#include "../../numeric.h"

struct BangVocabCrossEntropy {
  BangArray logits, targets, maximum, inverse, loss;
  int rows, width;
};
void launch_bang_vocab_cross_entropy_strided(BangVocabCrossEntropy, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangVocabCrossEntropy a) {
  for (int r = taskId; r < a.rows; r += taskDim) {
    const int k = read_index(a.targets, r, a.width);
    const int base = r * a.width;
    float peak = -INFINITY;
    for (int j = 0; j < a.width; ++j) {
      const float x = load(a.logits, base + j);
      if (x > peak || x != x) peak = x;
    }
    float sum = 0.f, error = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const float term = expf(load(a.logits, base + j) - peak) - error;
      const float next = sum + term;
      error = (next - sum) - term;
      sum = next;
    }
    store(a.maximum, r, peak);
    store(a.inverse, r, 1.f / sum);
    store(a.loss, r, k < 0 ? NAN : (peak - load(a.logits, base + k)) + logf(sum));
  }
}
} // namespace
void launch_bang_vocab_cross_entropy_strided(BangVocabCrossEntropy a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/vocab_cross_entropy.h>
namespace {
struct Native final : Numeric<contracts::VocabCrossEntropy> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!floating(a.logits) || a.logits.dtype() == DataType::kFloat32)
      return Support::No("requires reduced-precision logits");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.logits.numel()) return;
    launch_bang_vocab_cross_entropy_strided({array_of(a.logits), array_of(a.targets), array_of(a.row_max),
        array_of(a.inverse_sum), array_of(a.loss),
        int(a.logits.size(0)), int(a.logits.size(1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
