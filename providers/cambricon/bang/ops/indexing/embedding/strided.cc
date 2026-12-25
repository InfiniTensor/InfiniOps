#include "../../numeric.h"

struct BangEmbedding {
  BangArray input, weight, out;
  int count, width, vocabulary;
};
void launch_bang_embedding_strided(BangEmbedding, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangEmbedding a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int r = read_index(a.input, i / a.width, a.vocabulary);
    if (r >= 0) store(a.out, i, load(a.weight, r * a.width + i % a.width));
  }
}
} // namespace
void launch_bang_embedding_strided(BangEmbedding a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/embedding.h>
namespace {
struct Native final : Numeric<contracts::Embedding> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.max_norm || !floating(a.weight)) return Support::No("read-only floating embedding only");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_embedding_strided({array_of(a.input), array_of(a.weight), array_of(a.out),
        int(a.out.numel()), int(a.weight.size(1)), int(a.weight.size(0))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
