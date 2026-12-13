#ifndef INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_HYGON_FUSED_ADD_RMS_NORM_KERNEL_CUH_

#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::hygon_fused_rms_detail {

struct alignas(16) Pack {
  __nv_bfloat16 v[8];
};
template <int threads, int packs, bool full>
__global__ __launch_bounds__(threads) void FusedAddRmsNormVec(
    Pack* input, int64_t input_pitch, Pack* residual, int64_t residual_pitch,
    const Pack* weight, int num_packs, float eps) {
  using Cast = Caster<Device::Type::kHygon>;
  if constexpr (full) num_packs = threads * packs;
  input += blockIdx.x * input_pitch;
  residual += blockIdx.x * residual_pitch;
  float values[packs][8];
  float squares = 0;
#pragma unroll
  for (int j = 0; j < packs; ++j) {
    const int p = threadIdx.x + j * threads;
    if (!full && p >= num_packs) continue;
    auto x = input[p], r = residual[p];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      r.v[i] = Cast::Cast<__nv_bfloat16>(Cast::Cast<float>(x.v[i]) +
                                         Cast::Cast<float>(r.v[i]));
      values[j][i] = Cast::Cast<float>(r.v[i]);
      squares += values[j][i] * values[j][i];
    }
    residual[p] = r;
  }

  using Reduce = cub::BlockReduce<float, threads>;
  __shared__ typename Reduce::TempStorage tmp;
  __shared__ float inv_rms;
  const float sum = Reduce(tmp).Sum(squares);
  if (!threadIdx.x) inv_rms = rsqrtf(sum / (num_packs * 8) + eps);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < packs; ++j) {
    const int p = threadIdx.x + j * threads;
    if (!full && p >= num_packs) continue;
    Pack x, w;
    if (weight) w = weight[p];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float y = values[j][i] * inv_rms;
      if (weight) y *= Cast::Cast<float>(w.v[i]);
      x.v[i] = Cast::Cast<__nv_bfloat16>(y);
    }
    input[p] = x;
  }
}

}  // namespace infini::ops::hygon_fused_rms_detail

#endif
