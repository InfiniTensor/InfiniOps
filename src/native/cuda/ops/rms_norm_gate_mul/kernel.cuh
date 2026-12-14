#ifndef INFINI_OPS_CUDA_RMS_NORM_GATE_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_GATE_MUL_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"

namespace infini::ops {

// out = rmsnorm(x, w, eps) * act(gate). The sum of squares, the block size and
// every rounding step match RmsNormKernel followed by Sigmoid/Silu and Mul, so
// the fused result is bit-identical to the three-kernel path.
template <unsigned int block_size, Device::Type kDev, typename TData,
          typename TWeight>
__global__ void RmsNormGateMulKernel(TData* __restrict__ y,
                                     const TData* __restrict__ x,
                                     const TWeight* __restrict__ w,
                                     const TData* __restrict__ gate, size_t dim,
                                     float epsilon, bool sigmoid_gate,
                                     int64_t gate_group_stride,
                                     int64_t gate_head_stride, size_t heads) {
  const size_t row = blockIdx.x;
  auto* y_ptr = y + row * dim;
  const auto* x_ptr = x + row * dim;
  const auto* g_ptr = gate + (row / heads) * gate_group_stride +
                      (row % heads) * gate_head_stride;

  float ss = 0;
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(x_ptr[i]);
    ss += value * value;
  }
  using BlockReduce = cub::BlockReduce<float, block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  ss = BlockReduce(temp_storage).Sum(ss);

  __shared__ float rms;
  if (threadIdx.x == 0) {
    rms = Caster<kDev>::template Cast<float>(
        rsqrtf(ss / Caster<kDev>::template Cast<float>(dim) + epsilon));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const float normed =
        Caster<kDev>::template Cast<float>(Caster<kDev>::template Cast<TData>(
            Caster<kDev>::template Cast<float>(x_ptr[i]) *
            Caster<kDev>::template Cast<float>(w[i]) * rms));
    const float g = Caster<kDev>::template Cast<float>(g_ptr[i]);
    const float raw =
        sigmoid_gate ? 1.0f / (1.0f + expf(-g)) : g / (1.0f + expf(-g));
    const float activated = Caster<kDev>::template Cast<float>(
        Caster<kDev>::template Cast<TData>(raw));
    y_ptr[i] = Caster<kDev>::template Cast<TData>(normed * activated);
  }
}

}  // namespace infini::ops

#endif
