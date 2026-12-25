#include "../../inference.h"

struct BangBlockTopkTopPMask {
  BangArray logits, out;
  int block, k;
  float top_p;
};
void launch_bang_block_topk_top_p_mask_strided(BangBlockTopkTopPMask, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangBlockTopkTopPMask a) {
  __nram__ float mass[1024], score[1024];
  __nram__ int keep[1024];
  const int width = a.logits.shape[1];
  for (int b = taskId; b < a.logits.shape[0] / a.block; b += taskDim) {
    for (int e = 0; e < width; ++e) {
      mass[e] = 0;
      keep[e] = 0;
    }
    for (int row = b*a.block; row < (b+1)*a.block; ++row) {
      float max_logit = -INFINITY;
      for (int e = 0; e < width; ++e) {
        const float x = load(a.logits, row*width+e);
        score[e] = x == x ? x : -INFINITY;
        max_logit = fmaxf(max_logit, score[e]);
      }
      if (max_logit == -INFINITY) continue;
      float total = 0;
      for (int e = 0; e < width; ++e)
        total += max_logit == INFINITY ? float(score[e] == INFINITY) : expf(score[e]-max_logit);
      for (int j = 0; j < a.k; ++j) {
        int best = 0;
        for (int e = 1; e < width; ++e) if (score[e] > score[best]) best = e;
        if (score[best] == -INFINITY) break;
        const float w = max_logit == INFINITY ? float(score[best] == INFINITY) : expf(score[best]-max_logit);
        mass[best] += w/total;
        score[best] = -INFINITY;
      }
    }
    float total = 0, kept = 0;
    for (int e = 0; e < width; ++e) total += mass[e];
    for (int j = 0; j < width; ++j) {
      int best = 0;
      for (int e = 1; e < width; ++e) if (mass[e] > mass[best]) best = e;
      if (j && (mass[best] <= 0 || (a.top_p < 1.f && kept >= a.top_p*total))) break;
      keep[best] = 1;
      kept += mass[best];
      mass[best] = -1.f;
    }
    for (int i = b*a.block*width; i < (b+1)*a.block*width; ++i)
      store(a.out, i, keep[i%width] ? load(a.logits, i) : -INFINITY);
  }
}
} // namespace
void launch_bang_block_topk_top_p_mask_strided(BangBlockTopkTopPMask a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/block_topk_top_p_mask.h>
namespace {
struct Native final : Numeric<contracts::BlockTopkTopPMask> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU BlockTopkTopPMask exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.logits.size(1) <= 1024 && v.block_size <= 1024;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_block_topk_top_p_mask_strided({
        array_of(a.logits), array_of(a.out), int(v.block_size), int(v.top_k), float(v.top_p)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
