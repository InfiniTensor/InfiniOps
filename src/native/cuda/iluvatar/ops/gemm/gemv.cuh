#ifndef INFINI_OPS_ILUVATAR_GEMM_GEMV_CUH_
#define INFINI_OPS_ILUVATAR_GEMM_GEMV_CUH_

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "device.h"
#include "tensor.h"

namespace infini::ops::iluvatar_bf16_gemv {

constexpr int kThreads = 256;
constexpr int kGroup = 32;
constexpr int kOutputs = 8;
constexpr int kTile = kThreads / kGroup * kOutputs;

// Aligned projections prefer more independent row groups.
// Unaligned down projections reuse activations across rows.
constexpr int kProjectionThreads = 128;
constexpr int kProjectionRows = kProjectionThreads / kGroup;

// Packed [N,K] storage viewed as [K,N]. Descriptors may be reused with
// new addresses. Accept only full tiles and bounded block-local offsets.
inline bool CanLaunch(const Tensor& a, const Tensor& b, const Tensor& y) {
  constexpr auto bf16 = DataType::kBFloat16;
  if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 || a.dtype() != bf16 ||
      b.dtype() != bf16 || y.dtype() != bf16 ||
      a.device().type() != Device::Type::kIluvatar ||
      a.device() != b.device() || a.device() != y.device()) {
    return false;
  }
  const auto k = a.size(1);
  const auto n = y.size(1);
  if (a.size(0) != 1 || y.size(0) != 1 || b.size(0) != k || b.size(1) != n ||
      k < 256 || k > 16384 || k % 4 != 0 || n < 1024 || a.stride(1) != 1 ||
      y.stride(1) != 1 || b.stride(0) != 1 ||
      b.stride(1) != static_cast<Tensor::Stride>(k)) {
    return false;
  }
  if (k % 64 == 0) {
    if (k % 1024 != 0 || n > 131072 || n % kProjectionRows != 0) return false;
  } else if (n > 32768 || n % kTile != 0) {
    return false;
  }
  const auto x = reinterpret_cast<std::uintptr_t>(a.data());
  const auto w = reinterpret_cast<std::uintptr_t>(b.data());
  const auto out = reinterpret_cast<std::uintptr_t>(y.data());
  return x && w && out && (x | w) % alignof(uint2) == 0 &&
         out % alignof(__nv_bfloat16) == 0 &&
         (out < x ? x - out >= 2 * n : out - x >= 2 * k) &&
         (out < w ? w - out >= 2 * n : out - w >= 2 * n * k);
}

#if defined(__IXCC__)
// One group reuses four activation values per lane across output rows.
// Keep the streaming weight descriptor uniform across the entire block.
template <int Outputs, int Threads>
__global__ void Gemv(const uint2* x, const uint2* weights, __nv_bfloat16* y,
                     int packs, float alpha) {
  const int lane = threadIdx.x % kGroup;
  const int first = threadIdx.x / kGroup * Outputs;
  const int tile = blockIdx.x * (Threads / kGroup * Outputs);
  weights += static_cast<std::size_t>(tile) * packs;
  float sums[Outputs] = {};
#pragma unroll(Outputs == 1 ? 2 : 1)
  for (int p = lane; p < packs; p += kGroup) {
    const uint2 a = x[p];
    uint2 w[Outputs];
#pragma unroll
    for (int i = 0; i < Outputs; ++i) {
      w[i] = __ldkop<2>(weights, (first + i) * packs + p);
    }
#pragma unroll
    for (int i = 0; i < Outputs; ++i) {
      float sum = __ivcorex_bfdot2(__builtin_bit_cast(v2bf16, a.x),
                                   __builtin_bit_cast(v2bf16, w[i].x), sums[i]);
      sums[i] = __ivcorex_bfdot2(__builtin_bit_cast(v2bf16, a.y),
                                 __builtin_bit_cast(v2bf16, w[i].y), sum);
    }
  }

#pragma unroll
  for (int i = 0; i < Outputs; ++i) {
    float sum = sums[i];
#pragma unroll
    for (int d = kGroup / 2; d > 0; d /= 2) {
      sum += __shfl_down_sync(0xffffffffu, sum, d, kGroup);
    }
    if (lane == 0) {
      y[tile + first + i] = __float2bfloat16_rn(alpha * sum);
    }
  }
}

template <int Outputs, int Threads>
inline void Launch(const Tensor& a, const Tensor& b, Tensor& y, float scale,
                   cudaStream_t stream) {
  constexpr int tile = Threads / kGroup * Outputs;
  Gemv<Outputs, Threads><<<y.size(1) / tile, Threads, 0, stream>>>(
      static_cast<const uint2*>(a.data()), static_cast<const uint2*>(b.data()),
      static_cast<__nv_bfloat16*>(y.data()), a.size(1) / 4, scale);
}

#endif

}  // namespace infini::ops::iluvatar_bf16_gemv

#endif
