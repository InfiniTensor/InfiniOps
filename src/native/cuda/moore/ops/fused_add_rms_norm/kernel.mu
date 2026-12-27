#include "kernel.cuh"

namespace infini::ops::moore_fused_add_rms_norm_detail {

__global__ void RetainResidualBFloat16DecodeVector(
    ResidualPack* input, ptrdiff_t input_stride, ResidualPack* residual,
    ptrdiff_t residual_stride, const ResidualPack* weight, float epsilon) {
  using MooreCaster = Caster<Device::Type::kMoore>;
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage reduction;
  __shared__ ResidualPack weights[kThreads];
  __shared__ ResidualPack rounded[kThreads];
  __shared__ float inverse_rms;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  const int tid = threadIdx.x;
  __musa_memcpy_g2s((Shared)(weights + tid), (Global)(weight + tid), 16, 128);

  auto* x = input + blockIdx.x * input_stride + tid;
  auto* r = residual + blockIdx.x * residual_stride + tid;
  const auto a = LoadActivation(x);
  const auto b = LoadActivation(r);
  ResidualPack sum;
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    sum.values[i] = MooreCaster::Cast<__mt_bfloat16>(
        MooreCaster::Cast<float>(a.values[i]) +
        MooreCaster::Cast<float>(b.values[i]));
  }
  *r = sum;
  rounded[tid] = sum;
  __syncthreads();

  // Preserve the scalar decode kernel's lane mapping and reduction order.
  float squared_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const int column = i * kThreads + tid;
    const float value = MooreCaster::Cast<float>(
        rounded[column / kValuesPerThread].values[column % kValuesPerThread]);
    squared_sum += value * value;
  }
  const float total = BlockReduce(reduction).Sum(squared_sum);
  if (tid == 0) {
    inverse_rms = rsqrtf(total / kHiddenSize + epsilon);
  }
  __musa_memcpy_g2s_wait();
  __syncthreads();

  const auto gamma = weights[tid];
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const float normalized = MooreCaster::Cast<float>(sum.values[i]) * inverse_rms;
    sum.values[i] = MooreCaster::Cast<__mt_bfloat16>(
        normalized * MooreCaster::Cast<float>(gamma.values[i]));
  }
  *x = sum;
}

}  // namespace infini::ops::moore_fused_add_rms_norm_detail
