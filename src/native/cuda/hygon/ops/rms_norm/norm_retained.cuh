#pragma once
#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::hygon_norm_retained {
template <class T>
__global__ void FusedRetained1024(T* input, int64_t xs, T* residual, int64_t rs,
                                  const T* weight, float eps) {
  input += blockIdx.x * xs;
  residual += blockIdx.x * rs;
  T values[4];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = threadIdx.x + j * 256;
    T rounded = Caster<Device::Type::kHygon>::template Cast<T>(
        Caster<Device::Type::kHygon>::template Cast<float>(input[i]) +
        Caster<Device::Type::kHygon>::template Cast<float>(residual[i]));
    values[j] = rounded;
    residual[i] = rounded;
    float v = Caster<Device::Type::kHygon>::template Cast<float>(rounded);
    ss += v * v;
  }
  using Reduction = cub::BlockReduce<float, 256>;
  __shared__ typename Reduction::TempStorage temp;
  __shared__ float inverse;
  ss = Reduction(temp).Sum(ss);
  if (threadIdx.x == 0) inverse = rsqrtf(ss / 1024.f + eps);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int i = threadIdx.x + j * 256;
    float v =
        Caster<Device::Type::kHygon>::template Cast<float>(values[j]) * inverse;
    if (weight)
      v *= Caster<Device::Type::kHygon>::template Cast<float>(weight[i]);
    input[i] = Caster<Device::Type::kHygon>::template Cast<T>(v);
  }
}
// Whole-wave inclusive reduction; every lane receives lane63's complete sum.
static __device__ __forceinline__ float Sum64(float sum) {
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0xb1, 0xf, 0xf, false));
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0x4e, 0xf, 0xf, false));
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0x141, 0xf, 0xf, false));
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0x140, 0xf, 0xf, false));
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0x142, 0xa, 0xf, false));
  sum += __uint_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_uint(sum), 0x143, 0xc, 0xf, false));
  return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sum), 63));
}
template <class T>
__global__ void Head128(T* out, int64_t ys0, int64_t ys1, const T* input,
                        int64_t xs0, int64_t xs1, const T* weight, size_t heads,
                        float eps) {
  input += blockIdx.x * xs0 + blockIdx.y * xs1;
  out += blockIdx.x * ys0 + blockIdx.y * ys1;
  const int lane = threadIdx.x;
  const float a =
      Caster<Device::Type::kHygon>::template Cast<float>(input[lane]);
  const float b =
      Caster<Device::Type::kHygon>::template Cast<float>(input[lane + 64]);
  float ss = 0;
  ss += a * a;
  ss += b * b;
  const float inv = rsqrtf(Sum64(ss) / 128.f + eps);
  out[lane] = Caster<Device::Type::kHygon>::template Cast<T>(__fmul_rn(
      __fmul_rn(a, inv),
      Caster<Device::Type::kHygon>::template Cast<float>(weight[lane])));
  out[lane + 64] = Caster<Device::Type::kHygon>::template Cast<T>(__fmul_rn(
      __fmul_rn(b, inv),
      Caster<Device::Type::kHygon>::template Cast<float>(weight[lane + 64])));
}
}  // namespace infini::ops::hygon_norm_retained
