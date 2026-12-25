#include "../../inference.h"

struct BangMoeAlignBlockSize {
  BangArray topk_ids, expert_map, sorted_token_ids, experts_ids, num_tokens_post_pad;
  int n, map_size, groups, block;
};
void launch_bang_moe_align_block_size_strided(BangMoeAlignBlockSize, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ int expert(const BangMoeAlignBlockSize &a, int i) {
  const int e = integer(a.topk_ids, i);
  if (!a.expert_map.data) return e;
  return e < 0 || e >= a.map_size ? -1 : integer(a.expert_map, e);
}
__mlu_global__ void compute(BangMoeAlignBlockSize a) {
  // One stable counting-sort pass over the flattened routes. Each group owns
  // a consecutive interval, including its padding, in the output buffers.
  __nram__ int next[1024];
  for (int e = 0; e < a.groups; ++e) next[e] = 0;
  for (int i = 0; i < a.n; ++i) {
    const int e = expert(a, i);
    if (e >= 0 && e < a.groups) ++next[e];
  }
  for (int i = 0; i < a.sorted_token_ids.shape[0]; ++i) write_id(a.sorted_token_ids, i, a.n);
  for (int i = 0; i < a.experts_ids.shape[0]; ++i) write_id(a.experts_ids, i, -1);
  int count = 0;
  for (int e = 0; e < a.groups; ++e) {
    const int rows = next[e];
    next[e] = count;
    for (int i = 0; i < rows; i += a.block) {
      write_id(a.experts_ids, count/a.block, e);
      count += a.block;
    }
  }
  for (int i = 0; i < a.n; ++i) {
    const int e = expert(a, i);
    if (e >= 0 && e < a.groups) write_id(a.sorted_token_ids, next[e]++, i);
  }
  write_id(a.num_tokens_post_pad, 0, count);
}
} // namespace
void launch_bang_moe_align_block_size_strided(BangMoeAlignBlockSize a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {1, 1, 1};
  compute<<<grid, cnrtFuncTypeBlock, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/moe_align_block_size.h>
namespace {
struct Native final : Numeric<contracts::MoeAlignBlockSize> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MoeAlignBlockSize exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.num_experts <= 1024 && v.block_size <= (1<<22);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_moe_align_block_size_strided({
        array_of(a.topk_ids), array_of(a.expert_map), array_of(a.sorted_token_ids),
        array_of(a.experts_ids), array_of(a.num_tokens_post_pad), int(a.topk_ids.numel()), int(a.expert_map ? a.expert_map->numel() : 0),
        int(v.num_experts), int(v.block_size)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
