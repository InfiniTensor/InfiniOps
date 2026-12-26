#pragma once
#include "norms.h"
#include "bfloat16.h"
#include "norm_reduce.h"
#include <cmath>

namespace infini::ops::aten_ops::gpu {
namespace norm_detail {

__device__ __forceinline__ float bf(float v) { return widen(narrow(v)); }

__device__ __forceinline__ float affine(const RmsRows &a, float u, int col) {
  const float w = widen(a.weight[col]);
  return a.offset ? bf(u * (1.f + w)) : bf(bf(u) * w);
}

// The two products must round before the sum. In the adjoint the sine
// factor is indexed by the source column, including non-repeated tables.
__device__ __forceinline__ float rotate(const RmsRows &a, float x, float partner,
                                        int row, int col, bool adjoint) {
  const int half_width = a.rotary / 2;
  const int index = (row / a.heads) * a.rotary + col;
  const bool left = col < half_width;
  const int other = index + (left ? half_width : -half_width);
  float p = bf(x * widen(a.cosine[index]));
  float q = bf(partner * widen(a.sine[adjoint ? other : index]));
  return bf(left == adjoint ? p + q : p - q);
}

__device__ __forceinline__ int partner(int col, int rotary) {
  return col + (col < rotary / 2 ? rotary / 2 : -rotary / 2);
}

// Q/K RoPE and the SiLU gate are post-normalization operators. The
// adjoint of either produces a BF16 value before differentiating RMS.
template<bool WriteGate>
__device__ __forceinline__ float incoming(const RmsRows &a, float u, int row, int col) {
  const int index = row * a.width + col;
  const float dy = widen(a.dy[index]);
  if (a.gate) {
    const float z = widen(a.gate[index]);
    const float den = 1.f + expf(-z);
    if constexpr (WriteGate) {
      const float s = 1.f / den;
      a.dgate[index] = narrow((dy * affine(a, u, col)) * (s * (1.f + z * (1.f - s))));
    }
    return bf(dy * (z / den));
  }
  if (col >= a.rotary) return dy;
  const int other = row * a.width + partner(col, a.rotary);
  return rotate(a, dy, widen(a.dy[other]), row, col, true);
}

template<int Threads, int Items, bool Backward>
__global__
#if defined(__HIP_PLATFORM_AMD__)
__launch_bounds__(Threads)
#endif
void run_rows(RmsRows a) {
  const int row = blockIdx.x;
  const int base = row * a.width, src = row * a.pitch;
  float x[Items], grad[Items];
  float dot = 0.f;
  const float saved = Backward ? a.inverse[row] : 0.f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (col >= a.width) break;
    float input = widen(a.x[src + col]);
    if constexpr (Backward) {
      const float u = input * saved;
      const float dy = incoming<true>(a, u, row, col);
      const float w = widen(a.weight[col]);
      const float p = a.offset ? dy * (1.f + w) : bf(dy * w);
      x[i] = u;
      grad[i] = p;
      dot += u * p;
    } else {
      if (a.residual) {
        const Bits sum = narrow(input + widen(a.residual[base + col]));
        a.sum[base + col] = sum;
        input = widen(sum);
      }
      x[i] = input;
      dot += input * input;
    }
  }
  const float mean = block_sum<Threads>(dot) / a.width;
  const float r = Backward ? saved : rsqrtf(mean + a.eps);
  if (!Backward && !threadIdx.x) a.inverse[row] = r;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (col >= a.width) break;
    const int index = base + col;
    if constexpr (Backward) {
      Bits dx = narrow(r * (grad[i] - mean * x[i]));
      if (a.residual) dx = narrow(widen(dx) + widen(a.residual[index]));
      if (a.sum) a.sum[index] = dx;
      a.out[index] = dx;
    } else {
      float y = affine(a, x[i] * r, col);
      if (col < a.rotary) {
        const int other = partner(col, a.rotary);
        float rotated = affine(a, widen(a.x[src + other]) * r, other);
        y = rotate(a, y, rotated, row, col, false);
      } else if (a.gate) {
        const float z = widen(a.gate[index]);
        y *= z / (1.f + expf(-z));
      }
      a.out[index] = narrow(y);
    }
  }
}

// Reduce weights from the original inputs. Re-reading the operands avoids
// an activation-sized FP32 workspace. Each tile writes a distinct result;
// the optional final reduction uses a deterministic order and no atomics.
template<int Columns, bool Final>
__global__ void weight_gradient(RmsRows a, float *partial, int parts) {
  constexpr int lanes = 256 / Columns;
  __shared__ float tile[256];
  const int lane = threadIdx.x / Columns, col = blockIdx.x * Columns + threadIdx.x % Columns;
  const int begin = Final ? 0 : blockIdx.y * 256;
  const int end = Final ? parts : (parts == 1 || begin + 256 > a.rows ? a.rows : begin + 256);
  float total = 0.f;
  for (int row = begin + lane; row < end; row += lanes) {
    if constexpr (Final) {
      total += partial[row * a.width + col];
    } else {
      float u = widen(a.x[row * a.pitch + col]) * a.inverse[row];
      float dy = incoming<false>(a, u, row, col);
      total += dy * (a.offset ? u : bf(u));
    }
  }
  tile[threadIdx.x] = total;
  __syncthreads();
#pragma unroll
  for (int step = 128; step >= Columns; step >>= 1) {
    if (threadIdx.x < step) tile[threadIdx.x] += tile[threadIdx.x + step];
    __syncthreads();
  }
  if (lane == 0) {
    if (Final || parts == 1) a.dw[col] = narrow(tile[threadIdx.x]);
    else partial[blockIdx.y * a.width + col] = tile[threadIdx.x];
  }
}

template<int Columns>
void reduce_weight(const RmsRows &a, float *partial) {
  const int parts = a.parts();
  const dim3 grid(a.width / Columns, parts);
  auto stream = GPU_STREAM();
  weight_gradient<Columns, false><<<grid, 256, 0, stream>>>(a, partial, parts);
  GPU_CHECK();
  if (parts > 1) {
    weight_gradient<Columns, true><<<grid.x, 256, 0, stream>>>(a, partial, parts);
    GPU_CHECK();
  }
}

template<int Threads, int Items>
void launch(const RmsRows &a) {
  auto stream = GPU_STREAM();
  if (a.dy) run_rows<Threads, Items, true><<<a.rows, Threads, 0, stream>>>(a);
  else run_rows<Threads, Items, false><<<a.rows, Threads, 0, stream>>>(a);
  GPU_CHECK();
}
} // namespace norm_detail

void rms(const RmsRows &a, float *partials) {
#ifdef GPU_RMS_BACKWARD
  if (GPU_RMS_BACKWARD(a)) return;
#endif
  if (a.width <= 128) norm_detail::launch<128, 1>(a);
  else if (a.width <= 256) norm_detail::launch<256, 1>(a);
  else if (a.width <= 1024) norm_detail::launch<256, 4>(a);
  else norm_detail::launch<512, 10>(a);
  if (a.dw) {
    if (a.width <= 256) norm_detail::reduce_weight<8>(a, partials);
    else norm_detail::reduce_weight<32>(a, partials);
  }
}
} // namespace infini::ops::aten_ops::gpu
