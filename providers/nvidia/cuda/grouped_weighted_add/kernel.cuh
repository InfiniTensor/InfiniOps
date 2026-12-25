// Adapted from InfiniOps commit 4d32ac4.
#pragma once

namespace infini::ops::nvidia::grouped_weighted_add {

template <typename T, int kBlockSize>
__global__ void GroupedWeightedAddKernel(
    T* __restrict__ out, const T* __restrict__ residual,
    const T* __restrict__ block_output, const T* __restrict__ injection_weight,
    const size_t num_rows, const size_t hidden_size, const size_t groups) {
  // Thread index in flattened space
  const size_t total = num_rows * groups * hidden_size;
  const size_t tid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (tid >= total) return;

  const size_t hidden_idx = tid % hidden_size;
  const size_t group_index = (tid / hidden_size) % groups;
  const size_t row = tid / (groups * hidden_size);

  const T block_val = block_output[row * hidden_size + hidden_idx];
  const T inj_w = injection_weight[row * groups + group_index];
  out[tid] = residual[tid] + block_val * inj_w;
}

} // namespace infini::ops::nvidia::grouped_weighted_add
