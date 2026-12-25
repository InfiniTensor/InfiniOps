#pragma once
#include "../sequence/device.h"

namespace {
struct Score {
  float value;
  Size id;
  __device__ bool ahead(Score other) const {
    return value > other.value || (value == other.value && id < other.id);
  }
};

// Traverse the score order without materializing a temporary token×expert
// matrix. Ties always use increasing expert ID, even for a padded row.
template<bool Sigmoid, bool Shared>
__global__ void select_routes(Floating logits, Floating bias, View padding,
                              Floating weights, IndexView ids, View offsets,
                              bool normalize, float cap, float floor_sum,
                              float scale, Floating shared, int64_t expert) {
  const Size rows = logits.sizes[0], experts = logits.sizes[1], width = weights.sizes[1];
  for (Size row = worker(); row < rows; row += workers()) {
    float maximum = -INFINITY, sum = 0;
    if (!Sigmoid) {
      for (Size i = 0; i < experts; ++i) {
        float x = logits.read(row * experts + i);
        if (cap > 0) x = cap * tanhf(x / cap);
        maximum = fmaxf(maximum, x);
      }
      for (Size i = 0; i < experts; ++i) {
        float x = logits.read(row * experts + i);
        if (cap > 0) x = cap * tanhf(x / cap);
        sum += expf(x - maximum);
      }
    }
    const bool pad = padding.ptr && padding.at<uint8_t>(row);
    Score prev{INFINITY, 0};
    float selected = 0;
    const Size k = width - Size(Shared);
    for (Size rank = 0; rank < k; ++rank) {
      Score best{-INFINITY, experts};
      float weight = 0;
      for (Size i = 0; i < experts; ++i) {
        float x = logits.read(row * experts + i);
        if (cap > 0) x = cap * tanhf(x / cap);
        float p = Sigmoid ? logistic(x) : expf(x - maximum) / sum;
        if (!isfinite(p)) p = 0;
        Score score{Shared ? x : p + bias.read(i), i};
        if ((!rank || prev.ahead(score)) && score.ahead(best)) {
          best = score;
          weight = p;
        }
      }
      prev = best;
      selected += weight;
      const Size pos = row * width + rank;
      weights.write(pos, weight);
      ids.write(pos, pad ? int64_t(-1) : int64_t(best.id));
      offsets.at<int32_t>(pos) = int32_t(rank * rows + row);
    }
    const float denom = fmaxf(selected, floor_sum);
    for (Size rank = 0; rank < k; ++rank) {
      const Size pos = row * width + rank;
      const float p = weights.read(pos);
      weights.write(pos, (normalize && denom > 0 ? p / denom : p) * scale);
    }
    if (Shared) {
      const Size pos = row * width + k;
      weights.write(pos, pad ? 0.f : logistic(shared.read(row)));
      ids.write(pos, pad ? -1 : expert);
      offsets.at<int32_t>(pos) = int32_t(k * rows + row);
    }
  }
}
} // namespace
