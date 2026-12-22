#pragma once
#include "native/cuda/hygon/ops/rms_norm/norm_retained.cuh"
namespace infini::ops::hygon_qk_rope {
template <class T>
__global__ void Fused(const int64_t* pos, T* q, T* k, const T* cos,
                      const T* sin, const T* qw, const T* kw, unsigned qheads,
                      int64_t qs, int64_t ks, int64_t qhs, int64_t khs,
                      int64_t cs, int64_t ss_stride, float eps) {
  const bool isq = blockIdx.y < qheads;
  const unsigned head = isq ? blockIdx.y : blockIdx.y - qheads,
                 lane = threadIdx.x;
  T* values =
      (isq ? q : k) + blockIdx.x * (isq ? qs : ks) + head * (isq ? qhs : khs);
  const T* weight = isq ? qw : kw;
  float a = Caster<Device::Type::kHygon>::template Cast<float>(values[lane]);
  float b =
      Caster<Device::Type::kHygon>::template Cast<float>(values[lane + 64]);
  float ss = 0;
  ss += a * a;
  ss += b * b;
  const float inv = rsqrtf(hygon_norm_retained::Sum64(ss) / 128.f + eps);
  // Preserve the observable low-precision norm rounding before the rotation.
  const T nr0 = Caster<Device::Type::kHygon>::template Cast<T>(__fmul_rn(
      __fmul_rn(a, inv),
      Caster<Device::Type::kHygon>::template Cast<float>(weight[lane])));
  const T nr1 = Caster<Device::Type::kHygon>::template Cast<T>(__fmul_rn(
      __fmul_rn(b, inv),
      Caster<Device::Type::kHygon>::template Cast<float>(weight[lane + 64])));
  const float x = Caster<Device::Type::kHygon>::template Cast<float>(nr0),
              y = Caster<Device::Type::kHygon>::template Cast<float>(nr1);
  const int64_t position = pos[blockIdx.x];
  const float c = Caster<Device::Type::kHygon>::template Cast<float>(
      cos[position * cs + lane]);
  const float sn = Caster<Device::Type::kHygon>::template Cast<float>(
      sin[position * ss_stride + lane]);
  if constexpr (std::is_same_v<T, half>) {
    float ys, yc, ox, oy;
    asm("v_mul_f32 %0, %1, %2" : "=v"(ys) : "v"(y), "v"(sn));
    asm("v_mul_f32 %0, %1, %2" : "=v"(yc) : "v"(y), "v"(c));
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(ox) : "v"(x), "v"(c), "v"(-ys));
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(oy) : "v"(x), "v"(sn), "v"(yc));
    values[lane] = Caster<Device::Type::kHygon>::template Cast<T>(ox);
    values[lane + 64] = Caster<Device::Type::kHygon>::template Cast<T>(oy);
  } else {
    values[lane] =
        Caster<Device::Type::kHygon>::template Cast<T>(x * c - y * sn);
    values[lane + 64] =
        Caster<Device::Type::kHygon>::template Cast<T>(y * c + x * sn);
  }
}
}  // namespace infini::ops::hygon_qk_rope
