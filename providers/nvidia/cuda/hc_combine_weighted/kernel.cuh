// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/hc_combine_weighted/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::hc_combine_weighted {

template <typename T, int kBlockSize>
__global__ void HcCombineWeightedKernel(
    T* __restrict__ out, const T* __restrict__ hyper_input,
    const T* __restrict__ block_output, const T* __restrict__ injection_weight,
    const size_t num_rows, const size_t hidden_size, const size_t hc_count) {
  // Thread index in flattened space
  const size_t total = num_rows * hc_count * hidden_size;
  const size_t tid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (tid >= total) return;

  const size_t hidden_idx = tid % hidden_size;
  const size_t hc_idx = (tid / hidden_size) % hc_count;
  const size_t row = tid / (hc_count * hidden_size);

  const T block_val = block_output[row * hidden_size + hidden_idx];
  const T inj_w = injection_weight[row * hc_count + hc_idx];
  out[tid] = hyper_input[tid] + block_val * inj_w;
}

} // namespace infini::ops::nvidia::hc_combine_weighted
