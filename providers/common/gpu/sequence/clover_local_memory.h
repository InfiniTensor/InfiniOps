#pragma once
#include "device.h"
#include <infini/ops/contracts/clover_local_memory.h>

namespace {
__device__ float inv_norm(Floating x, Size offset, Size width) {
  float squared = 0;
  for (Size i = 0; i < width; ++i) {
    const float z = x.read(offset + i);
    squared += z * z;
  }
  return 1.f / sqrtf(squared + 1.e-6f);
}

// One block per query and value head. The history contribution stays FP32,
// while Q, K and local probabilities use the reduced-precision boundaries.
__global__ void memory_attention(Floating q, Floating k, Floating v, Floating state,
                                IndexView slots, View valid, Floating scale, Floating bias,
                                Floating history_c, Floating out, Size block) {
  __shared__ float query[256], weights[32], history_factor;
  const Size lane = threadIdx.x, dk = q.sizes[3], dv = v.sizes[3], heads = v.sizes[2];
  for (Size task = blockIdx.x; task < heads * v.sizes[1]; task += gridDim.x) {
    const Size token = task / heads, head = task % heads, first = token / block * block;
    const Size slot = Size(slots.read(token / block));
    if (slot >= state.sizes[0] || !valid.at<int8_t>(token)) {
      for (Size j = lane; j < dv; j += blockDim.x) out.write(task * dv + j, 0);
      continue;
    }
    if (lane == 0) {
      const Size qrow = token * q.sizes[2] + head / (heads / q.sizes[2]);
      const float norm = inv_norm(q, qrow * dk, dk);
      for (Size j = 0; j < dk; ++j) query[j] = q.rounded(q.read(qrow * dk + j) * norm);
    }
    __syncthreads();
    if (lane < block) {
      const Size row = first + lane;
      weights[lane] = -INFINITY;
      if (valid.at<int8_t>(row)) {
        const Size krow = row * k.sizes[2] + head / (heads / k.sizes[2]);
        const float norm = inv_norm(k, krow * dk, dk);
        float dot = 0;
        for (Size j = 0; j < dk; ++j) dot += query[j] * k.rounded(k.read(krow * dk + j) * norm);
        weights[lane] = dot * scale.read(head);
      }
    }
    __syncthreads();
    if (lane == 0) {
      Size count = 0;
      for (Size j = 0; j < block; ++j) count += valid.at<int8_t>(first + j) != 0;
      const float prior = bias.read(head) + history_c.read(head) * logf(float(count) / 32.f);
      float max_logit = prior;
      for (Size j = 0; j < block; ++j) max_logit = fmaxf(max_logit, weights[j]);
      const float history_exp = expf(prior - max_logit);
      float sum = history_exp;
      for (Size j = 0; j < block; ++j) sum += (weights[j] = expf(weights[j] - max_logit));
      for (Size j = 0; j < block; ++j) weights[j] = v.rounded(weights[j] / sum);
      history_factor = history_exp / sum / sqrtf(float(dk));
    }
    __syncthreads();
    for (Size j = lane; j < dv; j += blockDim.x) {
      float history = 0, local = 0;
      const Size start = ((slot * heads + head) * dv + j) * dk;
      for (Size p = 0; p < dk; ++p) history += state.read(start + p) * query[p];
      for (Size p = 0; p < block; ++p)
        if (valid.at<int8_t>(first + p)) local += weights[p] * v.read(((first + p) * heads + head) * dv + j);
      out.write(task * dv + j, history * history_factor + local);
    }
    __syncthreads();
  }
}
struct Native final : RoutedKernel<contracts::CloverLocalMemory> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.block_size > 32 || a.q.size(3) > 256)
      return Support::No("local memory supports blocks <= 32 and key width <= 256");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size count = a.v.size(1) * a.v.size(2);
    if (!count) return;
    memory_attention<<<unsigned(std::min<Size>(count, 65535)), 128, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.q), Floating(a.k), Floating(a.v), Floating(a.state), IndexView(a.indices), View(a.valid),
        Floating(a.logit_scale), Floating(a.history_bias), Floating(a.history_c), Floating(a.out), v.block_size);
    check_launch();
  }
};
} // namespace
