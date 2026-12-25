#pragma once
#include "device.h"
#include <infini/ops/contracts/clover_coreset.h>

namespace {
// Each lane owns an expert. Reduce the full softmax denominator, then
// accumulate only the top-k contributions. All ties use lower expert ID.
constexpr unsigned capacity = 256;
__global__ void coreset(Floating logits, Floating out, Size rows, Size k, float threshold) {
  __shared__ float scores[capacity], reduce[capacity];
  const Size e = threadIdx.x, n = logits.sizes[1];
  for (Size tile = blockIdx.x; tile < logits.sizes[0] / rows; tile += gridDim.x) {
    float mass = 0;
    for (Size t = 0; t < rows; ++t) {
      const float x = e < n ? logits.read((tile * rows + t) * n + e) : -INFINITY;
      scores[e] = reduce[e] = isnan(x) ? -INFINITY : x;
      __syncthreads();
      for (unsigned stride = capacity / 2; stride; stride >>= 1) {
        if (e < stride) reduce[e] = fmaxf(reduce[e], reduce[e + stride]);
        __syncthreads();
      }
      const float max_value = reduce[0];
      float exp_x = 0;
      if (max_value == INFINITY) exp_x = x == INFINITY ? 1.f : 0.f;
      else if (isfinite(x)) exp_x = expf(x - max_value);
      __syncthreads();
      reduce[e] = exp_x;
      __syncthreads();
      for (unsigned stride = capacity / 2; stride; stride >>= 1) {
        if (e < stride) reduce[e] += reduce[e + stride];
        __syncthreads();
      }
      if (exp_x > 0) {
        Size rank = 0;
        for (Size j = 0; j < n && rank < k; ++j)
          rank += scores[j] > x || (scores[j] == x && j < e);
        if (rank < k) mass += exp_x / reduce[0];
      }
      __syncthreads();
    }
    scores[e] = mass;
    __syncthreads();
    if (e < n) {
      float before = 0, total = 0;
      bool first = true;
      for (Size j = 0; j < n; ++j) {
        total += scores[j];
        if (scores[j] > mass || (scores[j] == mass && j < e)) {
          before += scores[j];
          first = false;
        }
      }
      const bool keep = first || (threshold >= 1 ? mass > 0 : before < threshold * total);
      for (Size t = 0; t < rows; ++t) {
        Size i = (tile * rows + t) * n + e;
        out.write(i, keep ? logits.read(i) : -INFINITY);
      }
    }
    __syncthreads();
  }
}
struct Native final : RoutedKernel<contracts::CloverCoreset> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.logits.size(1) > capacity) return Support::No("coreset supports at most 256 experts");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size count = a.logits.size(0) / v.block_size;
    if (!count) return;
    coreset<<<unsigned(std::min<Size>(count, 65535)), capacity, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.logits), Floating(a.out), v.block_size, v.top_k, float(v.top_p));
    check_launch();
  }
};
} // namespace
