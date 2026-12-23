// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/hc_combine_weighted_rms_norm/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::hc_combine_weighted_rms_norm {

// One block per (row, hc group). Vectorized path: kBlockSize threads, each
// owning kChunks * kVec contiguous elements. The loop bounds are compile-time
// so the per-thread values stay in registers. The scalar fallback handles
// wider element types and views that are not aligned for packed loads.
template <typename T, int kBlockSize, int kVec, int kChunks>
__global__ void HcCombineWeightedRmsNormKernel(
    T* __restrict__ combined, T* __restrict__ normed,
    const T* __restrict__ hyper_input, const T* __restrict__ block_output,
    const T* __restrict__ injection_weight, const T* __restrict__ weight,
    const size_t num_rows, const size_t hidden_size, const size_t hc_count,
    const float eps) {
  static_assert(kBlockSize * kVec * kChunks > 0, "empty tile");
  const size_t group = blockIdx.x;
  const size_t num_groups = num_rows * hc_count;
  if (group >= num_groups) return;

  const size_t group_offset = group * hidden_size;
  const size_t row = group / hc_count;
  const size_t hc_idx = group - row * hc_count;
  const T* block_row = block_output + row * hidden_size;
  const T inj_w = injection_weight[row * hc_count + hc_idx];
  using Vec = typename std::conditional<
      kVec == 8, uint4,
      typename std::conditional<kVec == 4, uint2, uint32_t>::type>::type;

  static_assert(sizeof(Vec) == sizeof(T) * kVec, "Invalid HC vector width");
  T values[kChunks * kVec];
  float local_sum = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const size_t i = (threadIdx.x + static_cast<size_t>(c) * kBlockSize) * kVec;
    const Vec hyper_packed =
        *reinterpret_cast<const Vec*>(hyper_input + group_offset + i);
    const Vec block_packed = *reinterpret_cast<const Vec*>(block_row + i);
    const T* hv = reinterpret_cast<const T*>(&hyper_packed);
    const T* bv = reinterpret_cast<const T*>(&block_packed);
    Vec out_packed;
    T* ov = reinterpret_cast<T*>(&out_packed);
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
      const T value = static_cast<T>(hv[q]) + static_cast<T>(bv[q]) * inj_w;
      ov[q] = value;
      values[c * kVec + q] = value;
      const float v = static_cast<float>(value);
      local_sum += v * v;
    }
    *reinterpret_cast<Vec*>(combined + group_offset + i) = out_packed;
  }

  __shared__ float s_sum[kBlockSize / 32];
  __shared__ float s_inv_rms;
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, distance);
  }
  if (threadIdx.x % 32 == 0) s_sum[threadIdx.x / 32] = local_sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int warp_count = kBlockSize / 32;
    float warp_sum = threadIdx.x < warp_count ? s_sum[threadIdx.x] : 0.0f;
#pragma unroll
    for (int distance = 16; distance > 0; distance >>= 1) {
      warp_sum += __shfl_xor_sync(0xffffffff, warp_sum, distance);
    }
    if (threadIdx.x == 0) {
      s_inv_rms = rsqrtf(warp_sum / static_cast<float>(hidden_size) + eps);
    }
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  const T* weight_group = weight + hc_idx * hidden_size;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const size_t i = (threadIdx.x + static_cast<size_t>(c) * kBlockSize) * kVec;
    const Vec weight_packed = *reinterpret_cast<const Vec*>(weight_group + i);
    const T* wv = reinterpret_cast<const T*>(&weight_packed);
    Vec out_packed;
    T* ov = reinterpret_cast<T*>(&out_packed);
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
      const float v = static_cast<float>(values[c * kVec + q]);
      const float w = static_cast<float>(wv[q]);
      ov[q] = static_cast<T>(v * inv_rms * w);
    }
    *reinterpret_cast<Vec*>(normed + group_offset + i) = out_packed;
  }
}

// Scalar fallback for hidden sizes the vectorized tiles do not cover. Same
// expression and reduction order; the per-thread values are re-read from the
// combined buffer in the second pass.
template <typename T, int kBlockSize>
__global__ void HcCombineWeightedRmsNormScalarKernel(
    T* __restrict__ combined, T* __restrict__ normed,
    const T* __restrict__ hyper_input, const T* __restrict__ block_output,
    const T* __restrict__ injection_weight, const T* __restrict__ weight,
    const size_t num_rows, const size_t hidden_size, const size_t hc_count,
    const float eps) {
  const size_t group = blockIdx.x;
  const size_t num_groups = num_rows * hc_count;
  if (group >= num_groups) return;
  const size_t group_offset = group * hidden_size;
  const size_t row = group / hc_count;
  const size_t hc_idx = group - row * hc_count;
  const T* block_row = block_output + row * hidden_size;
  const T inj_w = injection_weight[row * hc_count + hc_idx];
  float local_sum = 0.0f;
  for (size_t i = threadIdx.x; i < hidden_size; i += kBlockSize) {
    const T value = hyper_input[group_offset + i] + block_row[i] * inj_w;
    combined[group_offset + i] = value;
    const float v = static_cast<float>(value);
    local_sum += v * v;
  }
  __shared__ float s_sum[kBlockSize / 32];
  __shared__ float s_inv_rms;
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, distance);
  }
  if (threadIdx.x % 32 == 0) s_sum[threadIdx.x / 32] = local_sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int warp_count = kBlockSize / 32;
    float warp_sum = threadIdx.x < warp_count ? s_sum[threadIdx.x] : 0.0f;
#pragma unroll
    for (int distance = 16; distance > 0; distance >>= 1) {
      warp_sum += __shfl_xor_sync(0xffffffff, warp_sum, distance);
    }
    if (threadIdx.x == 0) {
      s_inv_rms = rsqrtf(warp_sum / static_cast<float>(hidden_size) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;
  const T* weight_group = weight + hc_idx * hidden_size;
  for (size_t i = threadIdx.x; i < hidden_size; i += kBlockSize) {
    const float v = static_cast<float>(combined[group_offset + i]);
    const float w = static_cast<float>(weight_group[i]);
    normed[group_offset + i] = static_cast<T>(v * inv_rms * w);
  }
}

} // namespace infini::ops::nvidia::hc_combine_weighted_rms_norm
