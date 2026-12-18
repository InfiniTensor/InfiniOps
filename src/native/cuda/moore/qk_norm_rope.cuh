#ifndef INFINI_OPS_MOORE_QK_NORM_ROPE_CUH_
#include <type_traits>
#define INFINI_OPS_MOORE_QK_NORM_ROPE_CUH_
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/mla_cache.cuh"
#include "native/cuda/moore/ops/rotary_embedding_quant/kernel.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"

namespace infini::ops {
namespace moore_qk_norm_rope_detail {
using B = __mt_bfloat16;
constexpr auto dev = Device::Type::kMoore;
__device__ __forceinline__ float roundb(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
struct EmptyTail {};
template <bool Store, bool Indexed = false, typename Tail = EmptyTail>
__global__ void fused(
    const B* q, const B* kv, const B* weight, const int64_t* positions,
    const float* cache, B* qo, B* ko, size_t heads, size_t stride, float eps,
    const int32_t* starts = nullptr, const int32_t* slots = nullptr,
    uint32_t count = 0, uint8_t* raw = nullptr, size_t pages = 0,
    size_t page_stride = 0, const B* index = nullptr,
    const float* projection = nullptr, const float* factors = nullptr,
    uint8_t* index_out = nullptr, float* scores = nullptr,
    size_t projection_stride = 0, size_t tokens = 0, Tail extra = {}) {
  if constexpr (!std::is_same_v<Tail, EmptyTail>) {
    const auto end = tokens * (heads + 1) + 8 * (tokens / count);
    if (blockIdx.x >= end) {
      extra(blockIdx.x - end, starts, slots, count, cache);
      return;
    }
  }
  if constexpr (Indexed) {
    // The final eight blocks per sequence handle two padded index rows.
    // Each warp owns one 128-wide head, independently of the QK blocks.
    if (blockIdx.x >= tokens * (heads + 1)) {
      const size_t id = blockIdx.x - tokens * (heads + 1), seq = id / 8,
                   j = id / 4 % 2;
      const size_t head = id % 4 * 16 + threadIdx.x / 32,
                   row = id / 4 * 64 + head;
      uint8_t* dst = index_out + row * 128;
      const int lane = threadIdx.x % 32;
      if (j >= count) {
        for (int col = lane; col < 128; col += 32) dst[col] = 0;
        if (!lane) scores[row] = 0;
        return;
      }
      const size_t token = seq * count + j;
      const float scale = moore_rotary_quant_detail::RotaryBlock<128, true>(
          index + (token * 64 + head) * 128, cache + positions[token] * 64, 64,
          64, 0, false, false, dst);
      if (!lane)
        scores[row] = roundb(projection[token * projection_stride + head]) *
                      scale * factors[0] * factors[1];
      return;
    }
  }
  const size_t i = threadIdx.x, t = blockIdx.x / (heads + 1),
               h = blockIdx.x % (heads + 1);
  bool key = h == heads;
  const size_t row = (t * heads + h) * 512;
  auto x = key ? kv + t * stride : q + row;
  __shared__ __align__(4) B values[Store ? 512 : 1];
  auto out = key ? (Store ? values : ko + t * 512) : qo + row;
  float v = __bfloat162float(x[i]);
  __shared__ float factor, sums[512];
  float w = key ? __bfloat162float(weight[i]) : 1.f;
  // Match the existing 512-thread weighted RMS reduction.
  if (key) {
    float s = SumSquared<512, dev, B, float>(x, 512);
    if (!i) factor = rsqrtf(s / 512 + eps);
  } else {
    // The first pair corresponds to the two loads of each of 256 lanes.
    sums[i] = roundb(v * v);
    __syncthreads();
#pragma unroll
    for (int k = 256; k >= 32; k /= 2) {
      if (i < k) sums[i] += sums[i + k];
      __syncthreads();
    }
    if (i < 32) {
      float s = sums[i];
#pragma unroll
      for (int k = 16; k; k /= 2) s += __shfl_down_sync(0xffffffffu, s, k);
      if (!i) factor = roundb(rsqrtf(roundb(roundb(s / 512) + eps)));
    }
  }
  __syncthreads();
  __shared__ B tail[64];
  B value = __float2bfloat16_rn(v * w * factor);
  if (i < 448)
    out[i] = value;
  else
    tail[i - 448] = value;
  __syncthreads();
  if (i < 32) {
    ApplyRotaryPair<dev, B, float, false>(tail, cache + positions[t] * 64, i,
                                          32, false);
    out[448 + 2 * i] = tail[2 * i];
    out[449 + 2 * i] = tail[2 * i + 1];
  }
  if constexpr (Store) {
    if (key) {
      // Physical ring offsets use past lengths, independent of RoPE IDs.
      const uint32_t batch = t / count;
      const int64_t slot = slots[batch];
      const int64_t physical =
          slot < 0 ? -1 : slot * 256 + ((starts[batch] + t % count) & 255);
      __syncthreads();
      if (i < 256)
        moore_mla_cache_detail::StoreRow(values, &physical, pages, 256,
                                         page_stride, raw, 0);
    }
  }
}

}  // namespace moore_qk_norm_rope_detail

}  // namespace infini::ops
#endif
