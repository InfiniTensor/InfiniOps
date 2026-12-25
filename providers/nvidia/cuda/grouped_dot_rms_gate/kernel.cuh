// Adapted from InfiniOps commit 4d32ac4.
#pragma once

namespace infini::ops::nvidia::grouped_dot_rms_gate {

template <int kBlockSize>
__device__ float GroupedDotRmsGateBlockSum(float local, float* warps, float* total) {
  for (int offset = 16; offset > 0; offset /= 2) {
    local += __shfl_down_sync(0xffffffff, local, offset);
  }
  if (threadIdx.x % 32 == 0) {
    warps[threadIdx.x / 32] = local;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float sum = threadIdx.x < kBlockSize / 32 ? warps[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (threadIdx.x == 0) {
      *total = sum;
    }
  }
  __syncthreads();
  return *total;
}

template <typename T, int kBlockSize>
__global__ void GroupedDotRmsGateKernel(const T* key, const T* value, const T* hidden,
                              const T* norm_key_w, const T* norm_query_w,
                              const T* norm_conv_w, float eps, T* gated,
                              T* normed, size_t width, size_t hidden_width,
                              size_t key_stride, size_t value_stride) {
  const size_t row = blockIdx.x;
  const size_t channel = blockIdx.y * width;
  const size_t offset = row * hidden_width + channel;
  key += row * key_stride + channel;
  value += row * value_stride;
  hidden += offset;
  gated += offset;
  normed += offset;
  norm_key_w += channel;
  norm_query_w += channel;
  norm_conv_w += channel;
  const float inv_width = 1.0f / static_cast<float>(width);

  __shared__ float warps[kBlockSize / 32];
  __shared__ float total;
  float key_sum = 0.0f;
  float query_sum = 0.0f;
  for (size_t i = threadIdx.x; i < width; i += kBlockSize) {
    const float k = static_cast<float>(key[i]);
    const float q = static_cast<float>(hidden[i]);
    key_sum += k * k;
    query_sum += q * q;
  }
  const float key_rms = rsqrtf(
      GroupedDotRmsGateBlockSum<kBlockSize>(key_sum, warps, &total) * inv_width + eps);
  const float query_rms = rsqrtf(
      GroupedDotRmsGateBlockSum<kBlockSize>(query_sum, warps, &total) * inv_width + eps);

  // Match the BF16/FP16 materialization boundaries of the reference.
  float dot = 0.0f;
  for (size_t i = threadIdx.x; i < width; i += kBlockSize) {
    const T k = static_cast<T>(static_cast<float>(key[i]) * key_rms *
                               (1.0f + static_cast<float>(norm_key_w[i])));
    const T q = static_cast<T>(static_cast<float>(hidden[i]) * query_rms *
                               (1.0f + static_cast<float>(norm_query_w[i])));
    dot += static_cast<float>(
        static_cast<T>(static_cast<float>(k) * static_cast<float>(q)));
  }
  const float rounded_dot = static_cast<float>(
      static_cast<T>(GroupedDotRmsGateBlockSum<kBlockSize>(dot, warps, &total)));
  const float d = static_cast<float>(
      static_cast<T>(rounded_dot * rsqrtf(static_cast<float>(width))));
  const float sign = d < 0.0f ? -1.0f : (d > 0.0f ? 1.0f : 0.0f);
  const float magnitude =
      static_cast<float>(static_cast<T>(sqrtf(fmaxf(fabsf(d), 1e-6f))));
  const float gate = static_cast<float>(
      static_cast<T>(1.0f / (1.0f + expf(-sign * magnitude))));

  float gated_sum = 0.0f;
  for (size_t i = threadIdx.x; i < width; i += kBlockSize) {
    const T g = static_cast<T>(gate * static_cast<float>(value[i]));
    gated[i] = g;
    const float g_fp32 = static_cast<float>(g);
    gated_sum += g_fp32 * g_fp32;
  }
  const float conv_rms = rsqrtf(
      GroupedDotRmsGateBlockSum<kBlockSize>(gated_sum, warps, &total) * inv_width + eps);
  for (size_t i = threadIdx.x; i < width; i += kBlockSize) {
    normed[i] = static_cast<T>(static_cast<float>(gated[i]) * conv_rms *
                               (1.0f + static_cast<float>(norm_conv_w[i])));
  }
}

} // namespace infini::ops::nvidia::grouped_dot_rms_gate
