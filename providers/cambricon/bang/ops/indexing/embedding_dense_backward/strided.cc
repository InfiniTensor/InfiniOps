#include "../../numeric.h"

struct BangEmbeddingDenseBackward {
  BangArray dy, indices, dw;
  int count, width, vocabulary, tokens, padding;
  bool normalize;
};
void launch_bang_embedding_dense_backward_strided(BangEmbeddingDenseBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangEmbeddingDenseBackward a) {
  // One writer per weight element, so repeated tokens need no atomics.
  for (int i = taskId; i < a.count; i += taskDim) {
    const int r = i / a.width;
    float sum = 0.f;
    int hits = 0;
    if (r != a.padding) {
      for (int t = 0; t < a.tokens; ++t) {
        if (read_index(a.indices, t, a.vocabulary) != r) continue;
        sum += load(a.dy, t * a.width + i % a.width);
        ++hits;
      }
    }
    store(a.dw, i, a.normalize && hits ? sum / hits : sum);
  }
}
} // namespace
void launch_bang_embedding_dense_backward_strided(BangEmbeddingDenseBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/embedding_dense_backward.h>
namespace {
struct Native final : Numeric<contracts::EmbeddingDenseBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.indices.numel() && a.grad_weight.numel() > (1u << 22) / a.indices.numel())
      return Support::No("small dense gradient table only");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.grad_weight.numel()) return;
    launch_bang_embedding_dense_backward_strided({array_of(a.grad_output), array_of(a.indices), array_of(a.grad_weight),
        int(a.grad_weight.numel()), int(a.grad_weight.size(-1)), int(a.grad_weight.size(0)),
        int(a.indices.numel()), int(v.padding_idx), v.scale_grad_by_freq},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
