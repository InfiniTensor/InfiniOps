#pragma once
#include "native/cuda/hygon/ops/rms_norm/norm_retained.cuh"
namespace infini::ops::hygon_qk_norm {
template <class T>
__global__ void Heads128(const T* q, const T* k, const T* qw, const T* kw,
                         T* qo, T* ko, int64_t qs0, int64_t qs1, int64_t ks0,
                         int64_t ks1, int64_t os0, int64_t os1, int64_t ps0,
                         int64_t ps1, unsigned qheads, float eps) {
  const bool is_q = blockIdx.y < qheads;
  const unsigned head = is_q ? blockIdx.y : blockIdx.y - qheads;
  const T* x = (is_q ? q : k) + blockIdx.x * (is_q ? qs0 : ks0) +
               head * (is_q ? qs1 : ks1);
  T* y = (is_q ? qo : ko) + blockIdx.x * (is_q ? os0 : ps0) +
         head * (is_q ? os1 : ps1);
  const T* w = is_q ? qw : kw;
  const unsigned lane = threadIdx.x;
  const float a = Caster<Device::Type::kHygon>::template Cast<float>(x[lane]);
  const float b =
      Caster<Device::Type::kHygon>::template Cast<float>(x[lane + 64]);
  float ss = 0;
  ss += a * a;
  ss += b * b;
  const float inv = rsqrtf(hygon_norm_retained::Sum64(ss) / 128.f + eps);
  y[lane] = Caster<Device::Type::kHygon>::template Cast<T>(
      __fmul_rn(__fmul_rn(a, inv),
                Caster<Device::Type::kHygon>::template Cast<float>(w[lane])));
  y[lane + 64] = Caster<Device::Type::kHygon>::template Cast<T>(__fmul_rn(
      __fmul_rn(b, inv),
      Caster<Device::Type::kHygon>::template Cast<float>(w[lane + 64])));
}
}  // namespace infini::ops::hygon_qk_norm
