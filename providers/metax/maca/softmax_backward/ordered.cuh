#pragma once
#include "../training_backend.h"
#include <infini/ops/contracts/softmax_backward.h>
#include <mcdnn/mcdnn.h>
#include <cstdint>
#include <cstring>

namespace infini::ops::metax::softmax_backward {

inline bool ordered_vision(const Tensor &y) {
  if (y.dtype() != DataType::kFloat32 || y.ndim() != 4 || y.size(0) != 1 ||
      (y.size(1) != 8 && y.size(1) != 16) || y.size(2) != 4096 || y.size(3) != 4096)
    return false;
  // Other library versions or device families can choose a different tree.
  mcDeviceProp_t prop{};
  int runtime = 0;
  return mcdnnGetVersion() == 1101 && mcRuntimeGetVersion(&runtime) == mcSuccess &&
         runtime == 3050 && mcGetDeviceProperties(&prop, y.device().index()) == mcSuccess &&
         std::strcmp(prop.name, "MetaX C500") == 0;
}

inline bool vector_aligned(const contracts::SoftmaxBackward::Args &a) {
  for (auto p : {a.grad_output.data(), a.output.data(), a.grad_input.data()})
    if (reinterpret_cast<std::uintptr_t>(p) % 16) return false;
  return true;
}

// Both inputs are FMA results or sums. If both are NaNs, the right
// subtree supplies the payload in the pinned instance kernel.
__device__ __forceinline__ float combine_partial(float left, float right) {
  return isnan(right) ? right : left + right;
}

// Match the C500 mcDNN 1101 instance reduction for a packed 4096-wide row.
// Each thread accumulates four contiguous products per 1024-column stripe.
// Keep both sources live until the reduction completes to avoid rereads.
__global__ void ordered_backward(const float4 *grad, const float4 *saved, float4 *__restrict__ out) {
  const unsigned lane = threadIdx.x % 64;
  const unsigned base = (blockIdx.y * gridDim.x + blockIdx.x) * 1024 + threadIdx.x;
  float4 g[4], y[4];
  float dot = 0.f;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    g[i] = grad[base + i * 256];
    y[i] = saved[base + i * 256];
    dot = fmaf(y[i].x, g[i].x, dot);
    dot = fmaf(y[i].y, g[i].y, dot);
    dot = fmaf(y[i].z, g[i].z, dot);
    dot = fmaf(y[i].w, g[i].w, dot);
  }
  // Fold strides 128 and 64 first. Each wave repeats the same final tree.
  __shared__ float partial[256];
  partial[threadIdx.x] = dot;
  __syncthreads();
  dot = combine_partial(combine_partial(partial[lane], partial[lane + 128]),
                        combine_partial(partial[lane + 64], partial[lane + 192]));
#pragma unroll
  for (int step = 32; step; step >>= 1)
    dot = combine_partial(dot, __shfl_xor_sync(~0ULL, dot, step, 64));
  dot = __shfl_sync(~0ULL, dot, 0, 64);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    out[base + i * 256] = make_float4((g[i].x - dot) * y[i].x, (g[i].y - dot) * y[i].y,
                                      (g[i].z - dot) * y[i].z, (g[i].w - dot) * y[i].w);
  }
}

inline void launch_ordered(const contracts::SoftmaxBackward::Args &a, mcStream_t stream) {
  const dim3 grid(32768, a.output.size(1) / 8);
  ordered_backward<<<grid, 256, 0, stream>>>(static_cast<const float4 *>(a.grad_output.data()),
      static_cast<const float4 *>(a.output.data()),
      static_cast<float4 *>(const_cast<void *>(a.grad_input.data())));
  metax_training::Backend::check_launch();
}
} // namespace infini::ops::metax::softmax_backward
