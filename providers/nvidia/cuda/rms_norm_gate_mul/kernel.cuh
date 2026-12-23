// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/rms_norm_gate_mul/kernel.cuh.
#pragma once
#include <cub/block/block_reduce.cuh>

namespace infini::ops::nvidia::rms_norm_gate_mul {

// out = rmsnorm(x, w, eps) * act(gate). The sum of squares, the block size and
// every rounding step match RmsNormKernel followed by Sigmoid/Silu and Mul, so
// the fused result is bit-identical to the three-kernel path.
template <unsigned int block_size, typename TData,
          typename TWeight>
__global__ void RmsNormGateMulKernel(
    TData* __restrict__ y, const TData* __restrict__ x,
    const TWeight* __restrict__ w, const TData* __restrict__ gate, size_t dim,
    float epsilon, bool sigmoid_gate, int64_t gate_group_stride,
    int64_t gate_head_stride, size_t heads, int64_t weight_stride) {
  const size_t row = blockIdx.x;
  auto* y_ptr = y + row * dim;
  const auto* x_ptr = x + row * dim;
  const auto* g_ptr = gate + (row / heads) * gate_group_stride +
                      (row % heads) * gate_head_stride;

  float ss = 0;
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const float value = static_cast<float>(x_ptr[i]);
    ss += value * value;
  }
  using BlockReduce = cub::BlockReduce<float, block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  ss = BlockReduce(temp_storage).Sum(ss);

  __shared__ float rms;
  if (threadIdx.x == 0) {
    rms = static_cast<float>(
        rsqrtf(ss / static_cast<float>(dim) + epsilon));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const float normed =
        static_cast<float>(static_cast<TData>(
            (static_cast<float>(x_ptr[i]) * rms) *
            static_cast<float>(w[static_cast<int64_t>(i) * weight_stride])));
    const float g = static_cast<float>(g_ptr[i]);
    const float raw =
        sigmoid_gate ? 1.0f / (1.0f + expf(-g)) : g / (1.0f + expf(-g));
    const float activated = static_cast<float>(
        static_cast<TData>(raw));
    y_ptr[i] = static_cast<TData>(normed * activated);
  }
}

} // namespace infini::ops::nvidia::rms_norm_gate_mul
