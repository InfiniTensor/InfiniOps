// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/hc_up_gate/kernel.cuh.
#pragma once
#include "../common/load_packed.cuh"

namespace infini::ops::nvidia::hc_up_gate {

// One warp per (row, output channel). Each contraction step is 256 wide, so each
// lane owns eight elements of every group row: one 16-byte load per group.
template <typename T, int kWarpsPerBlock, bool aligned>
__device__ __forceinline__ void HcUpGateImpl(
    T* __restrict__ mixed, T* __restrict__ inject, const T* __restrict__ down,
    const T* __restrict__ weight, const T* __restrict__ normed,
    const T* __restrict__ inject_logits, size_t rows, size_t hidden_size,
    size_t hc_count, size_t lowrank, size_t down_row_stride,
    size_t inject_row_stride) {
  const size_t warp =
      static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const size_t outputs = rows * hidden_size;
  if (warp < outputs) {
    const size_t row = warp / hidden_size;
    const size_t j = warp - row * hidden_size;
    const T* down_row = down + row * down_row_stride;
    const T* normed_row = normed + row * hc_count * hidden_size;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    // The activation vector is shared by every group, so compute each silu
    // once per lane instead of once per group.
    constexpr int kMaxGroups = 8;
    float group_dot[kMaxGroups];
    for (size_t g = 0; g < hc_count; ++g) group_dot[g] = 0.0f;
    for (size_t k = static_cast<size_t>(lane) * 8; k < lowrank; k += 256) {
      float act[8];
      {
        const uint4 down_packed = LoadPacked16<aligned>(down_row + k);
        const T* down_values = reinterpret_cast<const T*>(&down_packed);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          // Same expression and rounding as SiluKernel, applied to the bf16
          // value the down projection produced.
          const float x = static_cast<float>(down_values[q]);
          const float sig = __frcp_rn(__fadd_rn(1.0f, __expf(-x)));
          const T rounded =
              static_cast<T>(__fmul_rn(x, sig));
          act[q] = static_cast<float>(rounded);
        }
      }
      for (size_t g = 0; g < hc_count; ++g) {
        const T* weight_row = weight + (g * hidden_size + j) * lowrank;
        const uint4 weight_packed = LoadPacked16<aligned>(weight_row + k);
        const T* weight_values = reinterpret_cast<const T*>(&weight_packed);
        float dot = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          dot = fmaf(act[q],
                     static_cast<float>(weight_values[q]),
                     dot);
        }
        group_dot[g] += dot;
      }
    }
    float acc = 0.0f;
    for (size_t g = 0; g < hc_count; ++g) {
#pragma unroll
      for (int distance = 16; distance > 0; distance >>= 1) {
        group_dot[g] += __shfl_xor_sync(0xffffffffu, group_dot[g], distance);
      }
      const T gate = static_cast<T>(
          1.0f / (1.0f + expf(-group_dot[g])));
      acc += static_cast<float>(gate) *
             static_cast<float>(
                 normed_row[g * hidden_size + j]);
    }
    if (lane == 0) {
      mixed[row * hidden_size + j] =
          static_cast<T>(acc * inv_hc);
    }
  }
  // The inject outputs number rows * hc_count, which can exceed one block.
  if (blockIdx.x == 0) {
    for (size_t idx = threadIdx.x; idx < rows * hc_count; idx += blockDim.x) {
      const size_t row = idx / hc_count;
      const size_t g = idx - row * hc_count;
      const float logit = static_cast<float>(
          inject_logits[row * inject_row_stride + g]);
      inject[idx] =
          static_cast<T>(2.0f / (1.0f + expf(-logit)));
    }
  }
}

template <typename T, int kWarpsPerBlock, bool aligned>
__global__ void HcUpGateKernel(T* mixed, T* inject, const T* down,
                               const T* weight, const T* normed,
                               const T* inject_logits, size_t rows,
                               size_t hidden_size, size_t hc_count,
                               size_t lowrank, size_t down_row_stride,
                               size_t inject_row_stride) {
  HcUpGateImpl<T, kWarpsPerBlock, aligned>(
      mixed, inject, down, weight, normed, inject_logits, rows, hidden_size,
      hc_count, lowrank, down_row_stride, inject_row_stride);
}

} // namespace infini::ops::nvidia::hc_up_gate
