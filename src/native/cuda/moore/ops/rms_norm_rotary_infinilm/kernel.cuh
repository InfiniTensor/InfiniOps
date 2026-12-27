#ifndef INFINI_OPS_MOORE_RMS_NORM_ROTARY_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_RMS_NORM_ROTARY_INFINILM_KERNEL_CUH_

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"

namespace infini::ops::moore_rms_norm_rotary_detail {

template <typename T, int Dim, int Threads>
__device__ __forceinline__ void NormalizeLocal(const T* input, const T* weight,
                                               int64_t position,
                                               const float* cache,
                                               size_t rot_dim, float eps,
                                               __mt_bfloat16* out) {
  constexpr auto device = Device::Type::kMoore;
  using Convert = Caster<device>;
  const float total = SumSquared<Threads, device, T, float>(input, Dim);
  __shared__ float rms;
  __shared__ T row[Dim];
  if (!threadIdx.x) rms = rsqrtf(total / Dim + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < Dim; i += Threads)
    row[i] = Convert::Cast<T>(Convert::Cast<float>(input[i]) *
                              Convert::Cast<float>(weight[i]) * rms);
  __syncthreads();
  const auto offset = Dim - rot_dim;
  for (int i = threadIdx.x; i < Dim / 2; i += Threads) {
    if (2 * i >= offset)
      ApplyRotaryPair<device, T, float, false>(
          row + offset, cache + position * rot_dim, i - offset / 2, rot_dim / 2,
          false);
    out[2 * i] = Convert::Cast<__mt_bfloat16>(row[2 * i]);
    out[2 * i + 1] = Convert::Cast<__mt_bfloat16>(row[2 * i + 1]);
  }
}

template <typename T, int Dim, int Threads>
__device__ __forceinline__ void NormalizeRow(const T* input, const T* weight,
                                             const int64_t* positions,
                                             const float* cache, size_t rot_dim,
                                             float eps, __mt_bfloat16* out) {
  NormalizeLocal<T, Dim, Threads>(input + blockIdx.x * Dim, weight,
                                  positions[blockIdx.x], cache, rot_dim, eps,
                                  out);
}

template <typename T, int Dim, int Threads>
__global__ void Normalize(const T* input, const T* weight,
                          const int64_t* positions, const float* cache,
                          size_t rot_dim, float eps, __mt_bfloat16* out) {
  NormalizeRow<T, Dim, Threads>(input, weight, positions, cache, rot_dim, eps,
                                out + blockIdx.x * Dim);
}

}  // namespace infini::ops::moore_rms_norm_rotary_detail

#endif
