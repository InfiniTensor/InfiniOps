#pragma once
#include "lora.h"
#include "bfloat16.h"

namespace infini::ops::aten_ops::gpu {
namespace adapter_detail {
struct alignas(16) Vector {
  Bits value[8];
};

#if defined(__NVCC__)
// Each warp computes a complete 16x8 adapter tile. Tensor-core accumulation
// matches BF16 GEMM for cancellation-sensitive residuals, without an
// intermediate token-by-hidden allocation. Keep tail lanes active in MMA.
__global__ void add_forward(const Vector *left, const Vector *right, Bits *base,
                            int rows, int width, float scale) {
  const int group = (threadIdx.x / 4) % 8, pair = threadIdx.x % 4;
  const int row = blockIdx.y * 16 + group, col = blockIdx.x * 32 + threadIdx.x / 32 * 8;
  float v[4] = {};
#if __CUDA_ARCH__ >= 800
  const unsigned a0 = row < rows ? reinterpret_cast<const unsigned *>(left + row)[pair] : 0;
  const unsigned a1 = row + 8 < rows ? reinterpret_cast<const unsigned *>(left + row + 8)[pair] : 0;
  const unsigned b = reinterpret_cast<const unsigned *>(right + col + group)[pair];
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
               : "r"(a0), "r"(a1), "r"(b));
#else
  // A build targeting pre-Ampere devices has no BF16 MMA instruction.
  for (int i = 0; i < 4; ++i) {
    const int r = row + (i / 2) * 8;
    if (r < rows) {
      const auto w = right[col + pair * 2 + i % 2];
      for (int k = 0; k < 8; ++k)
        v[i] += widen(left[r].value[k]) * widen(w.value[k]);
    }
  }
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = row + (i / 2) * 8;
    if (r < rows) {
      const int index = r * width + col + pair * 2 + i % 2;
      const auto update = narrow(scale * widen(narrow(v[i])));
      base[index] = narrow(widen(base[index]) + widen(update));
    }
  }
}
#endif

// A block covers four token rows. Read each rank-8 projection vector and
// weight once, keeping both BF16 conversion points before the residual add.
template<bool Reverse>
__global__ void add(const Vector *left, const Bits *right, Bits *base,
                    int rows, int width, float scale) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int start = blockIdx.y * 4;
  if (col >= width) return;
  Vector w;
  if constexpr (Reverse) {
#pragma unroll
    for (int k = 0; k < 8; ++k) w.value[k] = right[k * width + col];
  } else {
    w = reinterpret_cast<const Vector *>(right)[col];
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (start + r >= rows) break;
    auto x = left[start + r];
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      sum += widen(x.value[k]) * widen(w.value[k]);
    const int index = (start + r) * width + col;
    float update = widen(narrow(sum));
    if constexpr (!Reverse) update = widen(narrow(scale * update));
    base[index] = narrow(widen(base[index]) + update);
  }
}

// Compute both rank-8 parameter gradients in one launch. The two products
// reduce the same axis and differ only in the layout of their destinations.
// Keep the entire reduction on chip, including the BF16-scaled incoming dU.
__global__ void parameters(const Bits *x, const Vector *dz, const Bits *du, const Vector *z,
                           Bits *da, Bits *db, int rows, int features, int hidden) {
  const int tile = blockIdx.x * 32;
  const bool second = tile >= features;
  const int width = second ? hidden : features;
  const int col = (second ? tile - features : tile) + threadIdx.x % 32;
  const int lane = threadIdx.x / 32;
  const Vector *small = second ? z : dz;
  const Bits *large = second ? du : x;
  float v[8] = {};
  for (int row = lane; row < rows; row += 8) {
    const auto p = small[row];
    const float q = widen(large[row * width + col]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] += q * widen(p.value[i]);
  }
  __shared__ float partial[8][256];
#pragma unroll
  for (int k = 0; k < 8; ++k) partial[k][threadIdx.x] = v[k];
  __syncthreads();
  // Each lane now finishes one rank and a contiguous group of columns.
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += partial[lane][k * 32 + threadIdx.x % 32];
  if (second) db[col * 8 + lane] = narrow(sum);
  else da[lane * width + col] = narrow(sum);
}
} // namespace adapter_detail

void add_adapter(const void *left, const void *right, void *base, int rows,
                 int width, float scale, bool reverse) {
  dim3 grid((width + 127) / 128, (rows + 3) / 4);
  auto x = static_cast<const adapter_detail::Vector *>(left);
  auto w = static_cast<const Bits *>(right);
  auto y = static_cast<Bits *>(base);
#if defined(__NVCC__)
  if (!reverse && width % 32 == 0) {
    dim3 tiles(width / 32, (rows + 15) / 16);
    auto weight = static_cast<const adapter_detail::Vector *>(right);
    adapter_detail::add_forward<<<tiles, 128, 0, GPU_STREAM()>>>(x, weight, y, rows, width, scale);
    GPU_CHECK();
    return;
  }
#endif
  if (reverse)
    adapter_detail::add<true><<<grid, 128, 0, GPU_STREAM()>>>(x, w, y, rows, width, scale);
  else
    adapter_detail::add<false><<<grid, 128, 0, GPU_STREAM()>>>(x, w, y, rows, width, scale);
  GPU_CHECK();
}

void adapter_parameters(const void *x, const void *dz, const void *du, const void *z,
                        void *da, void *db, int rows, int features, int hidden) {
  using V = adapter_detail::Vector;
  adapter_detail::parameters<<<(features + hidden) / 32, 256, 0, GPU_STREAM()>>>(
      static_cast<const Bits *>(x), static_cast<const V *>(dz), static_cast<const Bits *>(du),
      static_cast<const V *>(z), static_cast<Bits *>(da), static_cast<Bits *>(db), rows, features, hidden);
  GPU_CHECK();
}
} // namespace infini::ops::aten_ops::gpu
