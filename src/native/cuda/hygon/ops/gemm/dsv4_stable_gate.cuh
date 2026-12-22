#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace infini::ops {

namespace hygon_stable_gate {
constexpr int kK = 4096;
constexpr int kN = 256;
constexpr int kTile = 16;
constexpr int kWave = 64;

using Bf16Pack = short __attribute__((ext_vector_type(4)));
using DotPack = float __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ Bf16Pack
load_pack(const __nv_bfloat16* source) {
  Bf16Pack values;
  __builtin_memcpy(&values, source, sizeof(values));
  return values;
}

// A wave reuses its weight fragment for each 16-row tile. Tail lanes
// contribute zero input and still participate in the matrix instruction.
template <unsigned Columns = kN, unsigned RowTiles = 1>
static __global__ __launch_bounds__(kWave) void project(
    const __nv_bfloat16* input, const __nv_bfloat16* weight, float* output,
    size_t rows, float alpha) {
  const unsigned lane_row = threadIdx.x % kTile;
  const unsigned lane_group = threadIdx.x / kTile;
  const size_t first_row = size_t(blockIdx.x) * (RowTiles * kTile) + lane_row;
  const unsigned col_start = blockIdx.y * kTile;
#if defined(__gfx936__)
  DotPack dots[RowTiles]{};
  const auto* weight_row = weight + (col_start + lane_row) * kK;
#pragma unroll 2
  for (int k = 0; k < kK; k += kTile) {
    const int offset = k + 4 * lane_group;
    const auto b = load_pack(weight_row + offset);
#pragma unroll
    for (unsigned tile = 0; tile < RowTiles; ++tile) {
      const auto row = first_row + tile * kTile;
      const auto a =
          row < rows ? load_pack(input + row * kK + offset) : Bf16Pack{};
      dots[tile] = __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, dots[tile]);
    }
  }
#endif
#pragma unroll
  for (unsigned tile = 0; tile < RowTiles; ++tile) {
    const auto row = first_row + tile * kTile;
    if (row >= rows) continue;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned col = col_start + lane_group + 4 * i;
#if defined(__gfx936__)
      const float dot = dots[tile][i];
#else
      const auto* input_row = input + row * kK;
      const auto* weight_row = weight + col * kK;
      float dot = 0.0f;
      for (int k = 0; k < kK; ++k) {
        dot = fmaf(__bfloat162float(input_row[k]),
                   __bfloat162float(weight_row[k]), dot);
      }
#endif
      output[row * Columns + col] = __fmul_rn(dot, alpha);
    }
  }
}
}  // namespace hygon_stable_gate

}  // namespace infini::ops
