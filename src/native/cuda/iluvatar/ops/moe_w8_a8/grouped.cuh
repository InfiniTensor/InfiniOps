#pragma once

#include "native/cuda/iluvatar/caster.cuh"

namespace infini::ops::iluvatar_i8 {

// Up to 15 padding entries per expert, including a bucket for masked routes.
// Bound the work of the single-block histogram and skip sparse batches.
inline int GroupCapacity(size_t rows, size_t pairs, size_t experts, size_t h,
                         size_t p) {
  if (rows < 16 || experts > 255 || pairs < 2 * experts || pairs > 16384 ||
      h % 64 || p % 32)
    return 0;
  return ((pairs + 15 * (experts + 1)) / 16) * 16;
}

// The permutation is shared by both projections. Only the original pair
// index is scattered, so the weighted reduction still runs in top-k order.
static __global__ void GroupRoutes(int* order, const int* ids, int pairs,
                                   int experts, int capacity) {
  __shared__ int offsets[256];
  const int lane = threadIdx.x;
  offsets[lane] = 0;
  for (int i = lane; i < capacity; i += 256) order[i] = -1;
  __syncthreads();
  for (int i = lane; i < pairs; i += 256) {
    int e = ids[i];
    atomicAdd(&offsets[e >= 0 && e < experts ? e : experts], 1);
  }
  __syncthreads();
  if (!lane) {
    int start = 0;
    for (int e = 0; e <= experts; ++e) {
      int count = offsets[e];
      offsets[e] = start;
      start += (count + 15) & ~15;
    }
  }
  __syncthreads();
  for (int i = lane; i < pairs; i += 256) {
    int e = ids[i];
    order[atomicAdd(&offsets[e >= 0 && e < experts ? e : experts], 1)] = i;
  }
}

// Up to four 16 x 64 tiles per block. Compute W^T X^T directly from NN weights.
// Four adjacent column quartets supply four MMA fragments per wave.
template <int Split, int Tiles = 1,
          int Steps = Split == 4   ? 4
                      : Tiles == 4 ? 2
                                   : 1>
__global__ void GroupedProject(__nv_bfloat16* out, const int8_t* x,
                               const float* sx, const int8_t* w,
                               const float* sw, const int* ids,
                               const int* order, int experts, int routes,
                               int width, int cols) {
  using Vec = int __attribute__((ext_vector_type(4)));
  using Bytes = signed char __attribute__((ext_vector_type(8)));
  const int* tile = order + 16 * blockIdx.y;
  const int head = tile[0];
  if (head < 0) return;
  const int e = ids[head];
  const int col = blockIdx.x * 64;
  if (e < 0 || e >= experts) {
    for (int i = threadIdx.x; i < 16 * 64; i += blockDim.x) {
      const int pair = tile[i / 64];
      if (pair >= 0) out[pair * cols + col + i % 64] = __float2bfloat16(0.f);
    }
    return;
  }
  const int lane = threadIdx.x % 64, part = threadIdx.x / 64;
  const int pos = lane % 16, group = lane / 16;
  const int pair = tile[pos];
  // Only the first tile of each expert in a group owns its neighbors.
  // W1 and short-K W2 each reuse a weight fragment for up to four tiles.
  static_assert(Tiles == 1 || (Split == 1 && (Tiles == 2 || Tiles == 4)));
  int other[3] = {-1, -1, -1}, rows[3] = {};
  int count = 0;
  if constexpr (Tiles > 1) {
    const int slot = blockIdx.y % Tiles;
    if (slot && tile[-16] >= 0 && ids[tile[-16]] == e) return;
#pragma unroll
    for (int t = 0; t < Tiles - 1; ++t) {
      if (slot + t >= Tiles - 1 || blockIdx.y + t + 1 >= gridDim.y) break;
      const int* next = tile + (t + 1) * 16;
      if (next[0] < 0 || ids[next[0]] != e) break;
      other[t] = next[pos];
      rows[t] = (other[t] < 0 ? head : other[t]) / routes;
      ++count;
    }
  }
  const int row = (pair < 0 ? head : pair) / routes;
  const auto* a = w + size_t(e) * width * cols + col + group * 16;
  const auto* b = x + row * width + group * 4;
  Vec sum[4] = {}, extra[3][4] = {};
  // Four waves process a multiple of 512. A single wave also accepts
  // short widths with only one to three K fragments.
  for (int start = 0; start < width; start += Steps * Split * 32) {
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
      const int i = start + (step * Split + part) * 32;
      const Vec lo = *reinterpret_cast<const Vec*>(a + size_t(i + pos) * cols);
      const Vec hi =
          *reinterpret_cast<const Vec*>(a + size_t(i + pos + 16) * cols);
      auto accumulate = [&](Vec* dst, const int8_t* input) {
        const int2 v = make_int2(*reinterpret_cast<const int*>(input + i),
                                 *reinterpret_cast<const int*>(input + i + 16));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int2 u = make_int2(lo[j], hi[j]);
          dst[j] = __ivcorex_matrix_mad_i32x4_i8x8(__builtin_bit_cast(Bytes, u),
                                                   __builtin_bit_cast(Bytes, v),
                                                   dst[j]);
        }
      };
      accumulate(sum, b);
      if constexpr (Tiles > 1) {
#pragma unroll
        for (int t = 0; t < Tiles - 1; ++t)
          if (t < count) accumulate(extra[t], x + rows[t] * width + group * 4);
      }
    }
  }
  if constexpr (Split > 1) {
    __shared__ Vec partial[Split - 1][4][64];
    if (part) {
#pragma unroll
      for (int j = 0; j < 4; ++j) partial[part - 1][j][lane] = sum[j];
    }
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int s = 0; s < Split - 1; ++s)
#pragma unroll
      for (int j = 0; j < 4; ++j) sum[j] += partial[s][j][lane];
  }
  auto rescale = [](int acc, float scale, float weight) {
    const float dot = float(acc);
    const float first = dot * scale;
    return __float2bfloat16(isfinite(first) ? first * weight
                                            : dot * (scale * weight));
  };
  if constexpr (Split == 1 && Steps == 1) {
    if (routes == 1 && width <= 128 &&
        reinterpret_cast<uintptr_t>(out) % alignof(int2) == 0) {
      // Transpose short-K fragments into rows. One 16-lane group writes
      // 64 contiguous BF16 values, with four padding words between rows.
      __shared__ __align__(16) int dots[16][68];
      const int c = col + pos * 4;
      float weights[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) weights[j] = sw[size_t(e) * cols + c + j];
      auto write_tile = [&](const Vec* fragment, const int* rows) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q)
            dots[pos][q * 16 + j * 4 + group] = fragment[j][q];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = i * 4 + group;
          const int dst = rows[r];
          if (dst < 0) continue;
          const Vec values = *reinterpret_cast<const Vec*>(dots[r] + pos * 4);
          __nv_bfloat16 result[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            result[j] = rescale(values[j], sx[dst], weights[j]);
          *reinterpret_cast<int2*>(out + dst * cols + c) =
              __builtin_bit_cast(int2, result);
        }
      };
      write_tile(sum, tile);
#pragma unroll
      for (int t = 0; t < Tiles - 1; ++t) {
        if (t < count) {
          __syncthreads();  // Finish all reads before reusing dots.
          write_tile(extra[t], tile + 16 * (t + 1));
        }
      }
      return;
    }
  }
  auto store = [&](const Vec* values, int pair, int row) {
    if (pair < 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = col + q * 16 + j * 4 + group;
        const float weight = sw[size_t(e) * cols + c];
        out[pair * cols + c] = rescale(values[j][q], sx[row], weight);
      }
    }
  };
  store(sum, pair, row);
  if constexpr (Tiles > 1) {
#pragma unroll
    for (int t = 0; t < Tiles - 1; ++t) store(extra[t], other[t], rows[t]);
  }
}

}  // namespace infini::ops::iluvatar_i8
