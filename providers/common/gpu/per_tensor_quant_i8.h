#pragma once
#include "floating.h"
#include <infini/ops/contracts/per_tensor_quant_i8.h>

namespace {
// FP32 nonnegative scales have the same order as their signed bit patterns.
// The signed comparison also permits raising a negative zero seed.
__global__ void raise_scale(Floating x, View scale) {
  __shared__ float partial[256];
  const unsigned tid = threadIdx.x;
  float peak = 0.f;
  for (Size i = blockIdx.x * blockDim.x + tid; i < x.count; i += Size(gridDim.x) * blockDim.x)
    peak = fmaxf(peak, fabsf(x.read(i)));
  partial[tid] = peak;
  __syncthreads();
  for (unsigned step = 128; step; step >>= 1) {
    if (tid < step) partial[tid] = fmaxf(partial[tid], partial[tid + step]);
    __syncthreads();
  }
  if (!tid) atomicMax(&scale.at<int>(0), __float_as_int(partial[0] / 127.f));
}

__global__ void compute(Floating x, View packed, View scale, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const float v = x.read(i) * (1.f / scale.at(0));
    packed.at<std::int8_t>(i) = std::int8_t(fminf(127.f, fmaxf(-127.f, roundf(v))));
  }
}

struct Native final : FloatingKernel<contracts::PerTensorQuantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, &a.packed, DataType::kInt8);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.x.numel();
    if (!n) return;
    if (!v.is_static) {
      raise_scale<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(Floating(a.x), View(a.scale));
      check_launch();
    }
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.x), View(a.packed), View(a.scale), n);
    check_launch();
  }
};
} // namespace
