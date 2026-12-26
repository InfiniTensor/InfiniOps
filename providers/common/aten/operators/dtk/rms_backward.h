#pragma once
#include "../gpu/bfloat16.h"
#include "../gpu/norms.h"
#include <cstdint>

namespace infini::ops::aten_ops::gpu::dtk_rms {

struct alignas(4) Pair {
  Bits x, y;
};

__device__ __forceinline__ Pair load(const Bits *src) {
  Pair value;
  __builtin_memcpy(&value, __builtin_assume_aligned(src, 4), sizeof(value));
  return value;
}

// Each thread owns two adjacent lanes of the original 512-lane tree.
// Combine the high bits of the lane index first, then the two components
// last, preserving the scalar FP32 addition order.
__device__ __forceinline__ float reduce(float2 dot) {
  __shared__ float2 tile[256];
  __shared__ float result;
  const int t = threadIdx.x;
  tile[t] = dot;
  __syncthreads();
  if (t < 64) {
    dot.x = (dot.x + tile[t + 128].x) + (tile[t + 64].x + tile[t + 192].x);
    dot.y = (dot.y + tile[t + 128].y) + (tile[t + 64].y + tile[t + 192].y);
    tile[t] = dot;
  }
  __syncthreads();
  if (t < 32) {
    dot.x += tile[t + 32].x;
    dot.y += tile[t + 32].y;
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      dot.x += __shfl_xor(dot.x, delta, 32);
      dot.y += __shfl_xor(dot.y, delta, 32);
    }
    if (!t) result = dot.x + dot.y;
  }
  __syncthreads();
  return result;
}

// One 32-column tile per block. Preserve the eight interleaved FP32
// accumulators and combine row lanes in the original 4, 2, 1 order.
__device__ __forceinline__ void weight_tile4096(RmsRows a) {
  constexpr int columns = 32;
  const int t = threadIdx.x;
  const int col = blockIdx.x * columns + t % columns;
  float sum = 0.f;
#pragma unroll 8
  for (int row = t / columns; row < a.rows; row += 8) {
    const int index = row * 4096 + col;
    const float u = widen(a.x[index]) * a.inverse[row];
    sum += widen(a.dy[index]) * widen(narrow(u));
  }

  __shared__ float tile[8][columns];
  tile[t / columns][t % columns] = sum;
  __syncthreads();
  if (t < columns) {
    const float s0 = sum + tile[4][t];
    const float s1 = tile[1][t] + tile[5][t];
    const float s2 = tile[2][t] + tile[6][t];
    const float s3 = tile[3][t] + tile[7][t];
    a.dw[col] = narrow((s0 + s2) + (s1 + s3));
  }
}

template<int Width, bool WithWeight = false>
__global__ __launch_bounds__(256) void input_gradient(RmsRows a) {
  // In STD mode the two outputs are independent. Place the longer
  // weight tiles first, then one block per row for the input gradient.
  constexpr int tiles = WithWeight ? Width / 32 : 0;
  if constexpr (WithWeight) {
    static_assert(Width == 4096);
    if (blockIdx.x < tiles) {
      weight_tile4096(a);
      return;
    }
  }
  const int row = blockIdx.x - tiles;
  const float r = a.inverse[row];
  float2 dot = {0.f, 0.f};
  float2 u[Width / 512], p[Width / 512];
#pragma unroll
  for (int i = 0; i < Width / 512; ++i) {
    const int col = 2 * threadIdx.x + i * 512;
    const int index = row * Width + col;
    const auto x = load(a.x + index);
    const auto dy = load(a.dy + index);
    const auto w = load(a.weight + col);
    u[i] = {widen(x.x) * r, widen(x.y) * r};
    if (!WithWeight && a.offset) {
      p[i] = {widen(dy.x) * (1.f + widen(w.x)), widen(dy.y) * (1.f + widen(w.y))};
    } else {
      p[i] = {widen(narrow(widen(dy.x) * widen(w.x))), widen(narrow(widen(dy.y) * widen(w.y)))};
    }
    // Keep FP32 contraction explicit even when DTK vectorizes the pair.
    dot.x = fmaf(u[i].x, p[i].x, dot.x);
    dot.y = fmaf(u[i].y, p[i].y, dot.y);
  }
  const float mean = reduce(dot) / a.width;
#pragma unroll
  for (int i = 0; i < Width / 512; ++i) {
    const int index = row * Width + 2 * threadIdx.x + i * 512;
    const Pair dx{narrow(r * (p[i].x - mean * u[i].x)), narrow(r * (p[i].y - mean * u[i].y))};
    __builtin_memcpy(__builtin_assume_aligned(a.out + index, 4), &dx, sizeof(dx));
  }
}

// Preserve the eight interleaved row sums and binary tree of
// weight_gradient<32, false>. The wider OFFSET tile reads 32 contiguous
// bytes per row from each BF16 operand.
template<int Columns, int OffsetWidth = 0>
__global__ void weight_gradient(RmsRows a) {
  static_assert(Columns == 8 || Columns == 16);
  const int col = blockIdx.x * Columns + threadIdx.x % Columns;
  const int width = OffsetWidth ? OffsetWidth : a.width;
  float sum = 0.f;
#pragma unroll 8
  for (int row = threadIdx.x / Columns; row < a.rows; row += 8) {
    const int index = row * width + col;
    const float u = widen(a.x[index]) * a.inverse[row];
    sum += widen(a.dy[index]) * (OffsetWidth || a.offset ? u : widen(narrow(u)));
  }
  constexpr int split = Columns * 4;
  __shared__ float upper[split];
  if (threadIdx.x >= split) upper[threadIdx.x - split] = sum;
  __syncthreads();
  if (threadIdx.x < split) sum += upper[threadIdx.x];
  if constexpr (Columns == 16) {
    // Keep shuffles within 32 lanes even when a wave spans 64.
    __shared__ float quarter[32];
    if (threadIdx.x >= 32 && threadIdx.x < 64) quarter[threadIdx.x - 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) sum += quarter[threadIdx.x];
  }
  if (threadIdx.x < 32) {
    sum += __shfl_xor(sum, 16, 32);
    if constexpr (Columns == 8) sum += __shfl_xor(sum, 8, 32);
    if (threadIdx.x < Columns) a.dw[col] = narrow(sum);
  }
}

inline bool try_backward(const RmsRows &a) {
  if (!a.dy || a.residual || a.sum || a.gate || a.dgate || a.cosine || a.sine ||
      a.heads || a.rotary || a.rows < 256 || a.rows > 768 || a.pitch != a.width ||
      ((reinterpret_cast<std::uintptr_t>(a.x) | reinterpret_cast<std::uintptr_t>(a.dy) |
        reinterpret_cast<std::uintptr_t>(a.weight) | reinterpret_cast<std::uintptr_t>(a.out)) & 3))
    return false;
  // The 2560-wide OFFSET adjoint with dw uses five full 512-lane
  // groups. Keep the original dispatch for dx-only and STD calls.
  if (a.width != 2048 && a.width != 3584 && a.width != 4096 &&
      !(a.width == 2560 && a.offset && a.dw)) return false;
  auto stream = GPU_STREAM();
  if (a.width == 4096 && !a.offset && a.dw) {
    input_gradient<4096, true><<<a.rows + 4096 / 32, 256, 0, stream>>>(a);
    GPU_CHECK();
    return true;
  }
  switch (a.width) {
  case 2048: input_gradient<2048><<<a.rows, 256, 0, stream>>>(a); break;
  case 2560: input_gradient<2560><<<a.rows, 256, 0, stream>>>(a); break;
  case 3584: input_gradient<3584><<<a.rows, 256, 0, stream>>>(a); break;
  case 4096: input_gradient<4096><<<a.rows, 256, 0, stream>>>(a); break;
  default: return false;
  }
  GPU_CHECK();
  if (a.dw) {
    if (a.width == 2560)
      weight_gradient<16, 2560><<<2560 / 16, 128, 0, stream>>>(a);
    else
      weight_gradient<8><<<a.width / 8, 64, 0, stream>>>(a);
    GPU_CHECK();
  }
  return true;
}
} // namespace infini::ops::aten_ops::gpu::dtk_rms
