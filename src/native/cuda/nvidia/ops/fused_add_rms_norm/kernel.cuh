#ifndef INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_NVIDIA_FUSED_ADD_RMS_NORM_KERNEL_CUH_

#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/nvidia/caster.cuh"

namespace infini::ops::nvidia_fused_rms_detail {

template <class T>
struct alignas(16) Pack {
  static constexpr int kWidth = 16 / sizeof(T);
  T v[kWidth];
};

// A block owns one row. Keep the rounded residual in registers through the
// reduction; only valid vectors contribute, including in a partial last tile.
template <class T, int kThreads, int kPacks, bool kFull>
__global__ __launch_bounds__(kThreads) void FusedAddRmsNormVec(
    Pack<T>* input, int64_t input_pitch, Pack<T>* residual,
    int64_t residual_pitch, const Pack<T>* weight, int num_packs, float eps) {
  using Cast = Caster<Device::Type::kNvidia>;
  constexpr int width = Pack<T>::kWidth;
  if constexpr (kFull) num_packs = kThreads * kPacks;
  input += blockIdx.x * input_pitch;
  residual += blockIdx.x * residual_pitch;
  float values[kPacks][width];
  float squares = 0;
#pragma unroll
  for (int j = 0; j < kPacks; ++j) {
    const int p = threadIdx.x + j * kThreads;
    if (!kFull && p >= num_packs) continue;
    const auto x = input[p];
    auto r = residual[p];
#pragma unroll
    for (int i = 0; i < width; ++i) {
      r.v[i] =
          Cast::Cast<T>(Cast::Cast<float>(x.v[i]) + Cast::Cast<float>(r.v[i]));
      values[j][i] = Cast::Cast<float>(r.v[i]);
      squares += values[j][i] * values[j][i];
    }
    residual[p] = r;
  }

  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float inv_rms;
  const float total = Reduce(tmp).Sum(squares);
  if (!threadIdx.x) inv_rms = rsqrtf(total / (width * num_packs) + eps);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kPacks; ++j) {
    const int p = threadIdx.x + j * kThreads;
    if (!kFull && p >= num_packs) continue;
    Pack<T> x, w;
    if (weight) w = weight[p];
#pragma unroll
    for (int i = 0; i < width; ++i) {
      float y = values[j][i] * inv_rms;
      if (weight) y *= Cast::Cast<float>(w.v[i]);
      x.v[i] = Cast::Cast<T>(y);
    }
    input[p] = x;
  }
}

}  // namespace infini::ops::nvidia_fused_rms_detail

#endif
