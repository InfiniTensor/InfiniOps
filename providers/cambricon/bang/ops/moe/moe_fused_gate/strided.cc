#include "../../inference.h"

struct BangMoeFusedGate {
  BangArray weights, indices, input, bias;
  int groups, selected, shared;
  float scale;
  bool apply;
};
void launch_bang_moe_fused_gate_strided(BangMoeFusedGate, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMoeFusedGate a) {
  __nram__ float prob[1024], scores[1024], group[128];
  __nram__ int selected[128];
  const int experts = a.input.shape[1], stride = experts / a.groups;
  const int routes = a.weights.shape[1], k = routes - a.shared;
  for (int t = taskId; t < a.input.shape[0]; t += taskDim) {
    for (int g = 0; g < a.groups; ++g) {
      float best = -INFINITY, second = -INFINITY;
      for (int j = 0; j < stride; ++j) {
        const int e = g*stride+j;
        prob[e] = logistic(load(a.input, t*experts+e));
        const float x = prob[e] + load(a.bias, e);
        scores[e] = x;
        if (x > best) { second = best; best = x; }
        else if (x > second) second = x;
      }
      group[g] = best+second;
      selected[g] = 0;
    }
    for (int j = 0; j < a.selected; ++j) {
      int winner = -1;
      for (int g = 0; g < a.groups; ++g)
        if (!selected[g] && (winner < 0 || group[g] > group[winner])) winner = g;
      selected[winner] = 1;
    }
    float total = 0;
    for (int j = 0; j < k; ++j) {
      int winner = -1;
      for (int e = 0; e < experts; ++e)
        if (selected[e/stride] && (winner < 0 || scores[e] > scores[winner])) winner = e;
      scores[winner] = -INFINITY;
      total += prob[winner];
      write_id(a.indices, t*routes+j, winner);
    }
    for (int j = 0; j < routes; ++j) {
      const int p = t*routes+j;
      if (j >= k) write_id(a.indices, p, experts+j-k);
      const float w = j < k ? prob[integer(a.indices, p)]/total : 1.f/a.scale;
      store(a.weights, p, a.apply ? w*a.scale : w);
    }
  }
}
} // namespace
void launch_bang_moe_fused_gate_strided(BangMoeFusedGate a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/moe_fused_gate.h>
namespace {
struct Native final : Numeric<contracts::MoeFusedGate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MoeFusedGate exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.size(1) <= 1024 && v.groups <= 128;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_moe_fused_gate_strided({
        array_of(a.weights), array_of(a.indices), array_of(a.input),
        array_of(a.bias), int(v.groups), int(v.selected_groups), int(v.shared), v.scale, v.apply_scale},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
