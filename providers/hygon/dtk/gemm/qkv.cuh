#pragma once

#include <infini/ops/contracts/gemm.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infini::ops::hygon {

// DTK 26.04 can select an unavailable gfx936 MT64x64x64 solution for
// column-major TN (3456,64,1152). Larger row counts also submit this tile.
inline bool can_use_qkv(const contracts::Gemm::Args &args, const contracts::Gemm::Attrs &attrs,
                        int owner) {
  const auto &a = args.a;
  const auto &b = args.b;
  const auto &y = args.y;
  if (y.dtype() != DataType::kBFloat16 || a.ndim() != 2 || b.ndim() != 2 ||
      y.ndim() != 2 || attrs.trans_a.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
      a.size(1) != 1152 || y.size(1) != 3456 || y.size(0) < 64 || y.size(0) > 192 ||
      a.stride(0) != 1152 || a.stride(1) != 1 || y.stride(0) != 3456 || y.stride(1) != 1)
    return false;
  const int k_axis = attrs.trans_b.value_or(0);
  if (b.stride(k_axis) != 1 || b.stride(1 - k_axis) != 1152)
    return false;
  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, owner) != cudaSuccess || props.warpSize != 64 ||
      props.sharedMemPerBlock < 65536)
    return false;
  const auto *arch = std::strstr(props.name, "gfx936");
  return arch && (arch[6] == ':' || arch[6] == '\0');
}

using QkvPack = short __attribute__((ext_vector_type(8)));
using QkvAcc = float __attribute__((ext_vector_type(4)));

inline bool qkv_aligned(const contracts::Gemm::Args &args) {
  return (reinterpret_cast<std::uintptr_t>(args.a.data()) |
          reinterpret_cast<std::uintptr_t>(args.b.data())) % alignof(QkvPack) == 0;
}

struct QkvStore {
  __nv_bfloat16 *y;
  __device__ void operator()(int row, int col, float value) const {
    y[row * 3456 + col] = __float2bfloat16_rn(value);
  }
};

// Each wave computes 32x32 of a 64x64 output tile. Prefetch the next 128
// reduction elements while the current tile is in LDS. The XOR is its own
// inverse and spreads adjacent rows over distinct banks.
// For a single row tile, double buffering hides latency. With two or more
// tiles, use half the LDS to allow concurrent blocks on an individual CU.
template <int Stages, bool RowsFirst = false, bool Square = false, class Store>
__global__ void qkv_projection(const QkvPack *x, const QkvPack *w, Store store, int rows) {
#if defined(__CUDA_ARCH__) && !defined(__gfx936__)
#error "QKV projection requires the DTK gfx936 device frontend"
#endif
#ifdef __gfx936__
  constexpr int stride = 1152 / 8;
  __shared__ QkvPack a[Stages][64][16], b[Stages][64][16];
  const int lane = threadIdx.x % 16;
  const int group = threadIdx.x % 64 / 16;
  const int i = threadIdx.x / 64 % 2 * 32;
  const int j = threadIdx.x / 128 * 32;
  const int row = threadIdx.x / 16;
  const int first = (RowsFirst ? blockIdx.x : blockIdx.y) * 64;
  const int col = (RowsFirst ? blockIdx.y : blockIdx.x) * 64;
  QkvAcc sums[Square ? 4 : 1][2][2] = {};
  QkvPack ax[Stages][4], bw[Stages][4];
#pragma unroll
  for (int t = 0; t < Stages; ++t) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r = first + row + p * 16;
      ax[t][p] = x[(Stages == 2 ? r : min(r, rows - 1)) * stride + lane + t * 16];
      bw[t][p] = w[(col + row + p * 16) * stride + lane + t * 16];
    }
  }
#pragma unroll
  for (int tile = 0; tile < stride / 16; ++tile) {
    const int t = tile % Stages;
    // With two banks, the barrier in the intervening tile protects reuse.
    if constexpr (Stages == 1)
      __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      a[t][row + p * 16][lane ^ row] = ax[t][p];
      b[t][row + p * 16][lane ^ row] = bw[t][p];
    }
    __syncthreads();
    const int next = (tile + Stages) * 16;
    if (next < stride) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = first + row + p * 16;
        ax[t][p] = x[(Stages == 2 ? r : min(r, rows - 1)) * stride + next + lane];
        bw[t][p] = w[(col + row + p * 16) * stride + next + lane];
      }
    }
    // W first makes the 16 adjacent lanes write consecutive output columns.
    // Each pair of MMACs consumes all 32 K elements, with FP32 accumulators.
#pragma unroll
    for (int h = 0; h < 16; h += 4)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          auto u = a[t][i + r * 16 + lane][(h + group) ^ lane];
          auto v = b[t][j + c * 16 + lane][(h + group) ^ lane];
          // Square TN cycles through four partial sums in 64-element spans.
          auto &d = sums[Square ? (tile * 2 + h / 8) % 4 : 0];
          d[r][c] = __builtin_amdgcn_mmac_f32_16x16x16bf16(v.lo, u.lo, d[r][c]);
          d[r][c] = __builtin_amdgcn_mmac_f32_16x16x16bf16(v.hi, u.hi, d[r][c]);
        }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int out = first + i + r * 16 + group + 4 * p;
        if (Stages == 2 || out < rows) {
          auto value = sums[0][r][c][p];
          if constexpr (Square)
            value = (value + sums[1][r][c][p]) + (sums[2][r][c][p] + sums[3][r][c][p]);
          store(out, col + j + lane + c * 16, value);
        }
      }
#endif
}

inline void launch_qkv(const contracts::Gemm::Args &args, cudaStream_t stream) {
  const auto *x = static_cast<const QkvPack *>(args.a.data());
  const auto *w = static_cast<const QkvPack *>(args.b.data());
  auto *y = static_cast<__nv_bfloat16 *>(const_cast<void *>(args.y.data()));
  const int rows = args.y.size(0);
  const dim3 grid(3456 / 64, (rows + 63) / 64);
  if (rows == 64)
    qkv_projection<2><<<grid, 256, 0, stream>>>(x, w, QkvStore{y}, rows);
  else
    qkv_projection<1><<<grid, 256, 0, stream>>>(x, w, QkvStore{y}, rows);
  auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("launching QKV GEMM: ") + cudaGetErrorString(status));
}

} // namespace infini::ops::hygon
