#pragma once
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace {
template <class T, bool Store>
__global__ void MarsQkRmsRope(T* q, T* k, const T* qw, const T* kw,
                              const int64_t* position, const T* cos,
                              const T* sin, int heads, int64_t qs, int64_t ks,
                              int64_t qh, int64_t kh, int64_t cs, int64_t ss,
                              float eps, const T* value, int64_t vs,
                              const int64_t* slots, T* kc, T* vc,
                              int64_t capacity) {
  using Cast = Caster<Device::Type::kMars>;
  const int lane = threadIdx.x;
  const bool query = blockIdx.y < heads;
  const int h = query ? blockIdx.y : blockIdx.y - heads;
  T* row =
      (query ? q : k) + blockIdx.x * (query ? qs : ks) + h * (query ? qh : kh);
  const T* weight = query ? qw : kw;
  const int64_t pos = position[blockIdx.x];
  const float c = Cast::template Cast<float>(cos[pos * cs + lane]);
  const float s = Cast::template Cast<float>(sin[pos * ss + lane]);
  float a = Cast::template Cast<float>(row[lane]);
  float b = Cast::template Cast<float>(row[lane + 64]);
  float sum = a * a + b * b;
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 32);
  __shared__ float partial[2];
  if (!(lane & 31)) partial[lane / 32] = sum;
  __syncthreads();
  float inv = rsqrtf((partial[0] + partial[1]) * (1.f / 128.f) + eps);
  // Preserve the intermediate rounding of Mars RMSNorm.
  T u = Cast::template Cast<T>(a * Cast::template Cast<float>(weight[lane]) *
                               inv);
  T v = Cast::template Cast<T>(
      b * Cast::template Cast<float>(weight[lane + 64]) * inv);
  a = Cast::template Cast<float>(u);
  b = Cast::template Cast<float>(v);
  row[lane] = Cast::template Cast<T>(a * c - b * s);
  row[lane + 64] = Cast::template Cast<T>(b * c + a * s);
  if constexpr (Store) {
    if (!query) {
      const int64_t slot = slots[blockIdx.x];
      if (slot >= 0 && slot < capacity) {
        const int64_t dst = slot * 128 + lane;
        kc[dst] = row[lane];
        kc[dst + 64] = row[lane + 64];
        vc[dst] = value[blockIdx.x * vs + lane];
        vc[dst + 64] = value[blockIdx.x * vs + lane + 64];
      }
    }
  }
}
}  // namespace
}  // namespace infini::ops
