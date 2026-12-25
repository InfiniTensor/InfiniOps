#pragma once
#include "selection.h"
#include <infini/ops/contracts/moe_fused_gate.h>

namespace {
// Scores need to be kept only until the last selected group is known.
// The boundary includes the group ID so equal sums remain deterministic.
__global__ void group_gate(Floating x, Floating bias, Floating weights, View ids,
                           Size groups, Size take, Size shared, float scale, bool apply) {
  const Size experts = x.sizes[1], width = experts / groups, k = ids.sizes[1];
  for (Size row = worker(); row < x.sizes[0]; row += workers()) {
    float group_scores[64];
    for (Size g = 0; g < groups; ++g) {
      float first = -INFINITY, second = -INFINITY;
      for (Size e = g * width; e < (g + 1) * width; ++e) {
        const float p = logistic(x.read(row * experts + e)) + bias.read(e);
        second = fmaxf(second, fminf(first, p));
        first = fmaxf(first, p);
      }
      group_scores[g] = first + second;
    }
    Score bound{INFINITY, 0};
    for (Size i = 0; i < take; ++i) {
      Score best{-INFINITY, groups};
      for (Size g = 0; g < groups; ++g) {
        Score score{group_scores[g], g};
        if ((!i || bound.ahead(score)) && score.ahead(best)) best = score;
      }
      bound = best;
    }
    Score prev{INFINITY, 0};
    float total = 0;
    for (Size rank = 0; rank < k - shared; ++rank) {
      Score best{-INFINITY, experts};
      float weight = 0;
      for (Size e = 0; e < experts; ++e) {
        const Size g = e / width;
        if (bound.ahead({group_scores[g], g})) continue;
        const float p = logistic(x.read(row * experts + e));
        Score score{p + bias.read(e), e};
        if ((!rank || prev.ahead(score)) && score.ahead(best)) {
          best = score;
          weight = p;
        }
      }
      prev = best;
      total += weight;
      weights.write(row * k + rank, weight);
      ids.at<int32_t>(row * k + rank) = int32_t(best.id);
    }
    for (Size rank = 0; rank < k; ++rank) {
      const Size pos = row * k + rank;
      const bool extra = rank >= k - shared;
      if (extra) ids.at<int32_t>(pos) = int32_t(experts + rank - (k - shared));
      float w = extra ? 1.f / scale : weights.read(pos) / total;
      weights.write(pos, apply ? w * scale : w);
    }
  }
}

struct Native final : RoutedKernel<contracts::MoeFusedGate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.groups > 64) return Support::No("group selection supports at most 64 groups");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.input.size(0)) return;
    group_gate<<<blocks(a.input.size(0)), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.bias), Floating(a.weights), View(a.indices),
        v.groups, v.selected_groups, v.shared, v.scale, v.apply_scale);
    check_launch();
  }
};
} // namespace
