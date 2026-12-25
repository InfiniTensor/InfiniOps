#include "../../inference.h"

struct BangBlockHistoryAttention {
  BangArray q, k, v, state, indices, valid, logit_scale, history_bias, history_scale, out;
  int lanes, block;
  float reference_count;
};
void launch_bang_block_history_attention_strided(BangBlockHistoryAttention, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangBlockHistoryAttention a) {
  __nram__ float q[256], scores[128];
  const int dim = a.q.shape[3], width = a.v.shape[3];
  const int heads = a.v.shape[2], qh = a.q.shape[2], kh = a.k.shape[2];
  for (int i = taskId; i < a.lanes; i += taskDim) {
    const int row = i/heads, h = i%heads, b = row / a.block;
    const int slot = read_index(a.indices, b, a.state.shape[0]);
    if (slot < 0 || !flag(a.valid, row)) {
      for (int j = 0; j < width; ++j) store(a.out, i*width+j, 0);
      continue;
    }
    const int qi = (row*qh+h/(heads/qh))*dim;
    float qq = 0;
    for (int d = 0; d < dim; ++d) {
      q[d] = load(a.q, qi+d);
      qq += q[d]*q[d];
    }
    for (int d = 0; d < dim; ++d)
      q[d] = round_storage(q[d]/sqrtf(qq+1.e-6f), a.q.type);
    float peak = -INFINITY;
    int count = 0;
    for (int l = 0; l < a.block; ++l) {
      const int token = b*a.block+l;
      scores[l] = -INFINITY;
      if (!flag(a.valid, token)) continue;
      ++count;
      const int ki = (token*kh+h/(heads/kh))*dim;
      float kk = 0, score = 0;
      for (int d = 0; d < dim; ++d) {
        const float x = load(a.k, ki+d);
        kk += x*x;
      }
      for (int d = 0; d < dim; ++d)
        score += q[d]*round_storage(load(a.k, ki+d)/sqrtf(kk+1.e-6f), a.k.type);
      scores[l] = score*load(a.logit_scale, h);
      peak = fmaxf(peak, scores[l]);
    }
    const float history = load(a.history_bias, h) + load(a.history_scale, h)*logf(float(count)/a.reference_count);
    peak = fmaxf(history, peak);
    const float prior = expf(history-peak);
    float sum = prior;
    for (int l = 0; l < a.block; ++l) {
      scores[l] = expf(scores[l]-peak);
      sum += scores[l];
    }
    for (int j = 0; j < width; ++j) {
      float dot = 0, local = 0;
      for (int d = 0; d < dim; ++d)
        dot += q[d]*round_storage(load(a.state, ((slot*heads+h)*width+j)*dim+d), a.q.type);
      for (int l = 0; l < a.block; ++l)
        if (scores[l] > 0) local += round_storage(scores[l]/sum, a.v.type)*
                                       load(a.v, ((b*a.block+l)*heads+h)*width+j);
      store(a.out, i*width+j, local + dot*(prior/sum)/sqrtf(float(dim)));
    }
  }
}
} // namespace
void launch_bang_block_history_attention_strided(BangBlockHistoryAttention a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/block_history_attention.h>
namespace {
struct Native final : Numeric<contracts::BlockHistoryAttention> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU BlockHistoryAttention exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && v.block_size <= 128 && a.q.size(-1) <= 256 && a.v.size(-1) > 0;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_block_history_attention_strided({
        array_of(a.q), array_of(a.k), array_of(a.v),
        array_of(a.state), array_of(a.indices), array_of(a.valid),
        array_of(a.logit_scale), array_of(a.history_bias), array_of(a.history_scale),
        array_of(a.out), int(a.out.numel()/a.out.size(-1)), int(v.block_size), float(v.reference_count)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
