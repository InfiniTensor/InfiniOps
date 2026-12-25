#include "../../inference.h"

struct BangRotaryEmbeddingHostPositions {
  BangArray query, key, cos_sin_cache;
  int positions[128], q_heads, heads, width;
};
void launch_bang_rotary_embedding_host_positions_strided(BangRotaryEmbeddingHostPositions, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangRotaryEmbeddingHostPositions a) {
  for (int i = taskId; i < a.heads*a.width/2; i += taskDim) {
    const int half_width = a.width / 2, h = i / half_width, j = i % half_width;
    const auto &t = h < a.q_heads ? a.query : a.key;
    const int start = (h < a.q_heads ? h : h-a.q_heads) * a.width;
    const int idx = a.positions[start / t.shape[1]]*a.width + j;
    const float s = load(a.cos_sin_cache, idx+half_width), c = load(a.cos_sin_cache, idx);
    const float x = load(t, start+j), y = load(t, start+j+half_width);
    store(t, start+j, x*c - y*s);
    store(t, start+j+half_width, y*c + x*s);
  }
}
} // namespace
void launch_bang_rotary_embedding_host_positions_strided(BangRotaryEmbeddingHostPositions a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/rotary_embedding_host_positions.h>
namespace {
struct Native final : Numeric<contracts::RotaryEmbeddingHostPositions> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU RotaryEmbeddingHostPositions exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.positions.size() <= 128 && v.head_size <= INT32_MAX;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangRotaryEmbeddingHostPositions desc{
        array_of(a.query), array_of(a.key), array_of(a.cos_sin_cache),
        {}, int(a.query.numel()/v.head_size), int((a.query.numel()+a.key.numel())/v.head_size),
        int(v.head_size)};
    for (std::size_t i = 0; i < v.positions.size(); ++i) desc.positions[i] = int(v.positions[i]);
    launch_bang_rotary_embedding_host_positions_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
