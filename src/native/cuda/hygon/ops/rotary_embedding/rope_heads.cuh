#pragma once
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"
namespace infini::ops::hygon_rope_heads {
template <class T, class Cache, bool NeoX>
__global__ void RotateHeads128(const int64_t* positions, T* query, T* key,
                               const Cache* cache, int64_t cs, int64_t qs,
                               int64_t ks, int64_t qhs, int64_t khs,
                               size_t qheads, size_t kheads) {
  const size_t head = blockIdx.y, token = blockIdx.x;
  const bool isq = head < qheads;
  T* values = isq ? query + token * qs + head * qhs
                  : key + token * ks + (head - qheads) * khs;
  const Cache* cached = cache + positions[token] * cs;
  if constexpr (std::is_same_v<T, half>) {
    const unsigned xi = NeoX ? threadIdx.x : 2 * threadIdx.x;
    const unsigned yi = NeoX ? 64 + threadIdx.x : 2 * threadIdx.x + 1;
    const float x =
        Caster<Device::Type::kHygon>::template Cast<float>(values[xi]);
    const float y =
        Caster<Device::Type::kHygon>::template Cast<float>(values[yi]);
    const float c =
        Caster<Device::Type::kHygon>::template Cast<float>(cached[threadIdx.x]);
    const float sn = Caster<Device::Type::kHygon>::template Cast<float>(
        cached[64 + threadIdx.x]);
    float ys, yc, ox, oy;
    // Match generic FP32 product/FMA rounding before conversion to FP16.
    // An explicit FP32 FMA prevents compiler contraction into mixlo_f16.
    asm("v_mul_f32 %0, %1, %2" : "=v"(ys) : "v"(y), "v"(sn));
    asm("v_mul_f32 %0, %1, %2" : "=v"(yc) : "v"(y), "v"(c));
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(ox) : "v"(x), "v"(c), "v"(-ys));
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(oy) : "v"(x), "v"(sn), "v"(yc));
    values[xi] = Caster<Device::Type::kHygon>::template Cast<T>(ox);
    values[yi] = Caster<Device::Type::kHygon>::template Cast<T>(oy);
  } else {
    ApplyRotaryPair<Device::Type::kHygon, T, Cache, NeoX>(
        values, cached, threadIdx.x, 64, false);
  }
}
}  // namespace infini::ops::hygon_rope_heads
