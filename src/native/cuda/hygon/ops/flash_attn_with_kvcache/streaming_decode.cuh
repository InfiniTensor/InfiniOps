#pragma once
#include "decode.cuh"

namespace infini::ops::hygon_cache_decode {
// Keep one 1024-token tile in LDS regardless of the page-table capacity.
// Device lengths and physical page IDs are read on every graph replay.
template <class T, int D, int Waves = 16, int Group = 8>
__global__ __launch_bounds__(Waves * 64) void DecodeStreaming(
    T* out, const T* q, const T* k, const T* v,
    const int32_t* lengths, const int32_t* table, Layout s, float scale) {
  using Convert = Caster<Device::Type::kHygon>;
  constexpr int Tile = 64;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid / 64;
  const int sub = lane & (Group - 1), batch = blockIdx.y, head = blockIdx.x;
  const int kv = head / (s.heads / s.kv_heads);
  const int length = max(0, min(lengths[batch], s.blocks * s.page_size));
  const int count = length > wave ? 1 + (length - 1 - wave) / Waves : 0;
  __shared__ float score[Waves][Tile], partial[Waves][D];
  __shared__ float maxima[Waves], denom[Waves], coefficient[Waves];
  float query[D / Group], acc[D / 64] = {};
#pragma unroll
  for (int d = 0; d < D / Group; ++d)
    query[d] = Convert::template Cast<float>(
        q[batch * s.qb + head * s.qh + sub + Group * d]);
  float running_max = -INFINITY, running_sum = 0;
  for (int start = 0; start < count; start += Tile) {
    const int active = min(Tile, count - start);
    for (int i = lane / Group; i < active; i += 64 / Group) {
      const int token = wave + (start + i) * Waves;
      const int physical = table[batch * s.tb + token / s.page_size];
      float scaled = -INFINITY;
      if (physical >= 0 && physical < s.pages) {
        const int64_t ki = physical * s.kb +
                           (token % s.page_size) * s.kt + kv * s.kh;
        float dot = 0;
#pragma unroll
        for (int d = 0; d < D / Group; ++d)
          dot = fmaf(query[d], Convert::template Cast<float>(
                        k[ki + sub + Group * d]), dot);
#pragma unroll
        for (int delta = Group / 2; delta; delta /= 2)
          dot += __shfl_down_sync(0xffffffffffffffffull, dot, delta, Group);
        scaled = dot * scale;
      }
      if (sub == 0) score[wave][i] = scaled;
    }
    __syncwarp();
    float tile_max = lane < active ? score[wave][lane] : -INFINITY;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      tile_max = fmaxf(tile_max, __shfl_down_sync(
          0xffffffffffffffffull, tile_max, delta, 64));
    tile_max = __shfl_sync(0xffffffffffffffffull, tile_max, 0, 64);
    const float next_max = fmaxf(running_max, tile_max);
    const float rescale = running_max == -INFINITY ? 0 : expf(running_max - next_max);
#pragma unroll
    for (int d = 0; d < D / 64; ++d) acc[d] *= rescale;
    float p = lane < active && next_max != -INFINITY
                  ? expf(score[wave][lane] - next_max) : 0;
    if (lane < active) score[wave][lane] = p;
    float tile_sum = p;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      tile_sum += __shfl_down_sync(0xffffffffffffffffull, tile_sum, delta, 64);
    tile_sum = __shfl_sync(0xffffffffffffffffull, tile_sum, 0, 64);
    running_sum = running_sum * rescale + tile_sum;
    running_max = next_max;
    __syncwarp();
    for (int i = 0; i < active; ++i) {
      const int token = wave + (start + i) * Waves;
      const int physical = table[batch * s.tb + token / s.page_size];
      if (physical >= 0 && physical < s.pages) {
        const int64_t vi = physical * s.vb +
                           (token % s.page_size) * s.vt + kv * s.vh;
        const float weight = score[wave][i];
#pragma unroll
        for (int d = 0; d < D / 64; ++d)
          acc[d] = fmaf(weight, Convert::template Cast<float>(
                           v[vi + lane + 64 * d]), acc[d]);
      }
    }
    __syncwarp();
  }
  if (lane == 0) { maxima[wave] = running_max; denom[wave] = running_sum; }
#pragma unroll
  for (int d = 0; d < D / 64; ++d) partial[wave][lane + 64 * d] = acc[d];
  __syncthreads();
  if (wave == 0) {
    float maximum = lane < Waves ? maxima[lane] : -INFINITY;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      maximum = fmaxf(maximum, __shfl_down_sync(
          0xffffffffffffffffull, maximum, delta, 64));
    maximum = __shfl_sync(0xffffffffffffffffull, maximum, 0, 64);
    const float factor = lane < Waves && maximum != -INFINITY
                             ? expf(maxima[lane] - maximum) : 0;
    float total = lane < Waves ? factor * denom[lane] : 0;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      total += __shfl_down_sync(0xffffffffffffffffull, total, delta, 64);
    total = __shfl_sync(0xffffffffffffffffull, total, 0, 64);
    if (lane < Waves) coefficient[lane] = total > 0 ? factor / total : 0;
  }
  __syncthreads();
  for (int d = tid; d < D; d += Waves * 64) {
    float result = 0;
#pragma unroll
    for (int w = 0; w < Waves; ++w)
      result = fmaf(partial[w][d], coefficient[w], result);
    out[batch * s.ob + head * s.oh + d] = Convert::template Cast<T>(result);
  }
}
}  // namespace infini::ops::hygon_cache_decode
