#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::hygon_cache_decode {
struct Layout {
  int batch, heads, kv_heads, dim, page_size, pages, blocks;
  int64_t qb, qh, kb, kt, kh, vb, vt, vh, ob, oh, tb;
};

template <class T, int D, int Waves, int Capacity, int Group, bool SinglePage>
__global__ __launch_bounds__(Waves * 64) void DecodeLocalSoftmax(T* out, const T* q, const T* k, const T* v,
                                   const int32_t* lengths, const int32_t* table,
                                   Layout s, float scale) {
  using Convert = Caster<Device::Type::kHygon>;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid / 64,
            sub = lane & (Group - 1), batch = blockIdx.y, head = blockIdx.x,
            kv = head / (s.heads / s.kv_heads);
  const int length =
      max(0, min(lengths[batch], min(s.blocks * s.page_size, Capacity)));
  const int count = max(0, (length + Waves - 1 - wave) / Waves),
            only = SinglePage ? table[batch * s.tb] : 0;
  __shared__ float score[Waves][Capacity / Waves], partial[Waves][D],
      maxima[Waves], denom[Waves], coefficient[Waves];
  float query[D / Group];
#pragma unroll
  for (int d = 0; d < D / Group; ++d)
    query[d] = Convert::template Cast<float>(
        q[batch * s.qb + head * s.qh + sub + Group * d]);
  for (int i = lane / Group; i < count; i += 64 / Group) {
    int token = wave + i * Waves,
        physical =
            SinglePage ? only : table[batch * s.tb + token / s.page_size];
    float dot = -INFINITY;
    if (physical >= 0 && physical < s.pages) {
      int64_t ki = physical * s.kb +
                   (SinglePage ? token : token % s.page_size) * s.kt +
                   kv * s.kh;
      dot = 0;
#pragma unroll
      for (int d = 0; d < D / Group; ++d)
        dot = fmaf(query[d],
                   Convert::template Cast<float>(k[ki + sub + Group * d]), dot);
#pragma unroll
      for (int delta = Group / 2; delta; delta /= 2)
        dot += __shfl_down_sync(0xffffffffffffffffull, dot, delta, Group);
    }
    if (sub == 0) score[wave][i] = dot * scale;
  }
  __syncwarp();
  float maximum = -INFINITY;
  for (int i = lane; i < count; i += 64)
    maximum = fmaxf(maximum, score[wave][i]);
#pragma unroll
  for (int delta = 32; delta; delta /= 2)
    maximum = fmaxf(
        maximum, __shfl_down_sync(0xffffffffffffffffull, maximum, delta, 64));
  maximum = __shfl_sync(0xffffffffffffffffull, maximum, 0, 64);
  float sum = 0;
  for (int i = lane; i < count; i += 64) {
    float p = maximum == -INFINITY ? 0 : expf(score[wave][i] - maximum);
    score[wave][i] = p;
    sum += p;
  }
#pragma unroll
  for (int delta = 32; delta; delta /= 2)
    sum += __shfl_down_sync(0xffffffffffffffffull, sum, delta, 64);
  if (lane == 0) {
    maxima[wave] = maximum;
    denom[wave] = sum;
  }
  __syncwarp();
  float acc[D / 64] = {};
  for (int i = 0; i < count; ++i) {
    int token = wave + i * Waves,
        physical =
            SinglePage ? only : table[batch * s.tb + token / s.page_size];
    if (physical >= 0 && physical < s.pages) {
      int64_t vi = physical * s.vb +
                   (SinglePage ? token : token % s.page_size) * s.vt +
                   kv * s.vh;
      float p = score[wave][i];
#pragma unroll
      for (int d = 0; d < D / 64; ++d)
        acc[d] = fmaf(p, Convert::template Cast<float>(v[vi + lane + 64 * d]),
                      acc[d]);
    }
  }
#pragma unroll
  for (int d = 0; d < D / 64; ++d) partial[wave][lane + 64 * d] = acc[d];
  __syncthreads();
  if (wave == 0) {
    float global = lane < Waves ? maxima[lane] : -INFINITY;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      global = fmaxf(
          global, __shfl_down_sync(0xffffffffffffffffull, global, delta, 64));
    global = __shfl_sync(0xffffffffffffffffull, global, 0, 64);
    float factor =
        lane < Waves && global != -INFINITY ? expf(maxima[lane] - global) : 0;
    float total = lane < Waves ? factor * denom[lane] : 0;
#pragma unroll
    for (int delta = 32; delta; delta /= 2)
      total += __shfl_down_sync(0xffffffffffffffffull, total, delta, 64);
    total = __shfl_sync(0xffffffffffffffffull, total, 0, 64);
    if (lane < Waves) coefficient[lane] = total > 0 ? factor / total : 0;
  }
  __syncthreads();
  for (int d = tid; d < D; d += 64 * Waves) {
    float result = 0;
#pragma unroll
    for (int i = 0; i < Waves; ++i)
      result = fmaf(partial[i][d], coefficient[i], result);
    out[batch * s.ob + head * s.oh + d] = Convert::template Cast<T>(result);
  }
}
}  // namespace infini::ops::hygon_cache_decode
