#pragma once
#include "lora.inl"

namespace infini::ops::aten_ops::gpu {
namespace adapter_detail {
// Keep device GEMM rounding for the rank-8 product. Scale the rounded
// update and add it to the residual in one pass over the output.
__global__ void add_scaled(const Vector *delta, Vector *base, int vectors, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vectors) return;
  const Vector d = delta[i];
  Vector y = base[i];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const Bits update = narrow(scale * widen(d.value[j]));
    y.value[j] = narrow(widen(y.value[j]) + widen(update));
  }
  base[i] = y;
}
} // namespace adapter_detail

void add_scaled_adapter(const void *delta, void *base, int count, float scale) {
  using V = adapter_detail::Vector;
  const int vectors = count / 8;
  adapter_detail::add_scaled<<<(vectors + 255) / 256, 256, 0, GPU_STREAM()>>>(
      static_cast<const V *>(delta), static_cast<V *>(base), vectors, scale);
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu
