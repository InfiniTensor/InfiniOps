#pragma once

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "kernel_v2.cuh"
#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::expert_pack {

constexpr unsigned kM = 16, kN = 16, kK = 32;
constexpr unsigned kThreads = 256, kNTile = 64;
constexpr unsigned kDownColumns = 512;
static_assert(kDownColumns * sizeof(__nv_bfloat16) == 256 * sizeof(float));

struct Tile {
  uint32_t expert, start, count;
};

struct Plan {
  uint32_t* counts;
  uint32_t* cursors;
  uint32_t* routes;
  uint32_t* tile_count;
  Tile* tiles;
};

inline bool wide_decode_enabled(size_t tokens) {
  static const bool enabled = [] {
    const char* value = std::getenv("INFINIOPS_DSV4_WIDE_DECODE_EXPERTS");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled && tokens >= 1 && tokens <= 64;
}

inline bool tiny_enabled(bool routed) {
  static const bool use_routed = []() {
    const char* v = std::getenv("IND03_MOE_ROUTED");
    return !v || v[0] != '0';
  }();
  static const bool use_shared = []() {
    const char* v = std::getenv("IND03_MOE_SHARED");
    return !v || v[0] != '0';
  }();
  return routed ? use_routed : use_shared;
}
inline bool supported(size_t tokens, size_t experts, size_t hidden,
                      size_t inner, size_t top_k, bool routed) {
  // Wide speculative verification can share expert weights across the packed
  // request rows. This range uses the shared expert's wide-row scaling.
  const bool prefill = tokens >= (routed ? 1 : 128) && tokens <= 8192;
  return ((wide_decode_enabled(tokens) &&
           (routed ? tokens >= 1 : (tokens > 16 || tiny_enabled(false)))) ||
          prefill) &&
         hidden == 4096 && inner == 256 &&
         (routed ? experts == 256 && top_k == 6 : experts == 1 && top_k == 1);
}

inline bool available(int device) {
  cudaDeviceProp properties{};
  return cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
         properties.warpSize == 64 &&
         std::strstr(properties.name, "gfx936") != nullptr;
}

inline size_t max_tiles(size_t routes, size_t experts) {
  return routes / kM + experts;
}

inline size_t workspace_bytes(size_t routes, size_t experts) {
  return (2 * experts + routes + 1) * sizeof(uint32_t) +
         max_tiles(routes, experts) * sizeof(Tile);
}

inline Plan workspace(void* storage, size_t routes, size_t experts) {
  auto* counts = static_cast<uint32_t*>(storage);
  auto* cursors = counts + experts;
  auto* order = cursors + experts;
  auto* tile_count = order + routes;
  return {counts, cursors, order, tile_count,
          reinterpret_cast<Tile*>(tile_count + 1)};
}

static __global__ void Count(const int64_t* ids, unsigned routes,
                             unsigned experts, uint32_t* counts) {
  const unsigned route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const auto expert = ids[route];
  if (expert >= 0 && size_t(expert) < experts) atomicAdd(counts + expert, 1);
}

static __global__ void Build(Plan plan, unsigned experts) {
  uint32_t start = 0, tile = 0;
  for (unsigned expert = 0; expert < experts; ++expert) {
    plan.cursors[expert] = start;
    const uint32_t count = plan.counts[expert];
    for (uint32_t i = 0; i < count; i += kM)
      plan.tiles[tile++] = {expert, start + i, min(kM, count - i)};
    start += count;
  }
  *plan.tile_count = tile;
}

static __global__ void Scatter(const int64_t* ids, unsigned routes,
                               unsigned experts, Plan plan) {
  const unsigned route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const auto expert = ids[route];
  if (expert >= 0 && size_t(expert) < experts)
    plan.routes[atomicAdd(plan.cursors + expert, 1)] = route;
}

inline cudaError_t make_plan(cudaStream_t stream, const int64_t* ids,
                             unsigned routes, unsigned experts, Plan plan) {
  const auto status =
      cudaMemsetAsync(plan.counts, 0, experts * sizeof(uint32_t), stream);
  if (status != cudaSuccess) return status;
  const auto blocks = (routes + kThreads - 1) / kThreads;
  Count<<<blocks, kThreads, 0, stream>>>(ids, routes, experts, plan.counts);
  Build<<<1, 1, 0, stream>>>(plan, experts);
  Scatter<<<blocks, kThreads, 0, stream>>>(ids, routes, experts, plan);
  return cudaGetLastError();
}

using Int2 = int __attribute__((ext_vector_type(2)));
using Int4 = int __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ Int2 load8(const int8_t* row,
                                             unsigned offset) {
  return *reinterpret_cast<const Int2*>(row + offset);
}

static __device__ __forceinline__ Int4 mmac(Int2 a, Int2 b, Int4 c) {
#if defined(__gfx936__)
  return __builtin_hcu_mmac_i32_16x16x32_i8(a, b, c);
#else
  // Preserve the tile layout in compatible device binaries without the
  // intrinsic.
  const unsigned row = threadIdx.x % 16, group = threadIdx.x / 16 % 4;
  constexpr uint64_t mask = 0xffffffffffffffffull;
  for (unsigned k = 0; k < 4; ++k) {
    const Int2 aa{__shfl_sync(mask, a[0], row + 16 * k, 64),
                  __shfl_sync(mask, a[1], row + 16 * k, 64)};
    for (unsigned output = 0; output < 4; ++output) {
      const unsigned lane = group + 4 * output + 16 * k;
      const Int2 bb{__shfl_sync(mask, b[0], lane, 64),
                    __shfl_sync(mask, b[1], lane, 64)};
      c[output] = expert_wave::DotWord(aa[0], bb[0], c[output]);
      c[output] = expert_wave::DotWord(aa[1], bb[1], c[output]);
    }
  }
  return c;
#endif
}

template <bool Routed>
static __device__ __forceinline__ float Activate(int gate, int up,
                                                 float token_scale,
                                                 float gate_scale,
                                                 float up_scale, float limit,
                                                 bool joint = true) {
  using Convert = Caster<Device::Type::kHygon>;
  using deepseek_v4_w8a8_detail::ScaledDot;
  const auto cast_gate = Convert::template Cast<__nv_bfloat16>(
      ScaledDot(gate, token_scale, gate_scale, joint));
  const auto cast_up = Convert::template Cast<__nv_bfloat16>(
      ScaledDot(up, token_scale, up_scale, joint));
  float clipped_gate = fminf(Convert::template Cast<float>(cast_gate), limit);
  if constexpr (Routed) clipped_gate = fmaxf(clipped_gate, -limit);
  const float clipped_up =
      fminf(fmaxf(Convert::template Cast<float>(cast_up), -limit), limit);
  float gate_activation = clipped_gate / (1.0f + expf(-clipped_gate));
  if constexpr (Routed)
    gate_activation = Convert::template Cast<float>(
        Convert::template Cast<__nv_bfloat16>(gate_activation));
  return Convert::template Cast<float>(
      Convert::template Cast<__nv_bfloat16>(gate_activation * clipped_up));
}

template <bool Routed>
static __global__ void Gate(const int8_t* x, const float* input_scale,
                            const int8_t* weights, const float* scales,
                            float* activated, Plan plan, unsigned top_k,
                            unsigned hidden, unsigned inner, float limit) {
  if (blockIdx.x >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.x];
  const unsigned lane_row = threadIdx.x % kM, lane_k = threadIdx.x / kM % 4;
  const unsigned col = blockIdx.y * kNTile + threadIdx.x / 64 * kN;
  const bool valid = lane_row < tile.count;
  const auto route = valid ? plan.routes[tile.start + lane_row] : 0;
  const auto* input = x + size_t(route / top_k) * hidden;
  const auto gate_row = size_t(tile.expert) * 2 * inner + col;
  const auto* gate =
      weights + gate_row * hidden + lane_row * (Routed ? 16 : hidden);
  const auto* up = gate + size_t(inner) * hidden;
  Int4 g{}, u{};
  for (unsigned k = 0; k < hidden; k += kK) {
    const unsigned offset = k + lane_k * 8;
    const Int2 value = valid ? load8(input, offset) : Int2{};
    g = mmac(
        value,
        load8(gate, (Routed ? (offset / 16) * 256 + (offset % 16) : offset)),
        g);
    u = mmac(value,
             load8(up, (Routed ? (offset / 16) * 256 + (offset % 16) : offset)),
             u);
  }
  if (!valid) return;
  const float token_scale = input_scale[route / top_k];
#pragma unroll
  for (unsigned o = 0; o < 4; ++o) {
    const unsigned channel = lane_k + 4 * o;
    const auto scale = scales + gate_row + channel;
    activated[size_t(route) * inner + col + channel] =
        Activate<Routed>(g[o], u[o], token_scale, *scale, scale[inner], limit);
  }
}

template <bool Routed>
static __global__ void GateQuant(const int8_t* x, const float* input_scale,
                                 const int8_t* weights, const float* scales,
                                 int8_t* q_activated, float* activation_scale,
                                 Plan plan, unsigned top_k, unsigned hidden,
                                 unsigned inner, float limit) {
  if (blockIdx.x >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.x];
  const unsigned lane_row = threadIdx.x % kM;
  const unsigned lane_k = threadIdx.x / kM % 4;
  const unsigned wave = threadIdx.x / 64;
  const bool valid = lane_row < tile.count;
  const auto route = valid ? plan.routes[tile.start + lane_row] : 0;
  const auto* input = x + size_t(route / top_k) * hidden;
  const auto gate_row = size_t(tile.expert) * 2 * inner + wave * kN;
  const auto* gate =
      weights + gate_row * hidden + lane_row * (Routed ? 16 : hidden);
  const auto* up = gate + size_t(inner) * hidden;
  // Interleave four output tiles while keeping the input fragment in registers.
  constexpr unsigned slices = 256 / kNTile;
  Int4 g[slices]{}, u[slices]{};
  for (unsigned k = 0; k < hidden; k += kK) {
    const unsigned offset = k + lane_k * 8;
    const Int2 value = valid ? load8(input, offset) : Int2{};
#pragma unroll
    for (unsigned t = 0; t < slices; ++t) {
      const auto step = size_t(t) * kNTile * hidden;
      g[t] =
          mmac(value,
               load8(gate + step,
                     (Routed ? (offset / 16) * 256 + (offset % 16) : offset)),
               g[t]);
      u[t] = mmac(value,
                  load8(up + step, (Routed ? (offset / 16) * 256 + (offset % 16)
                                           : offset)),
                  u[t]);
    }
  }
  float activation[slices][4];
  float maximum = 0.0f;
  const float token_scale = input_scale[route / top_k];
#pragma unroll
  for (unsigned t = 0; t < slices; ++t) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const unsigned channel = t * kNTile + lane_k + 4 * o;
      const auto* scale = scales + gate_row + channel;
      activation[t][o] = Activate<Routed>(g[t][o], u[t][o], token_scale, *scale,
                                          scale[inner], limit);
      maximum = fmaxf(maximum, fabsf(activation[t][o]));
    }
  }
  // Each MMAC row occupies the same lane index in four wave64 segments.
  constexpr uint64_t mask = 0xffffffffffffffffull;
  maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 32, 64));
  maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 16, 64));
  __shared__ float maxima[4][kM];
  if (lane_k == 0) maxima[wave][lane_row] = maximum;
  __syncthreads();
  if (!valid) return;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i)
    maximum = fmaxf(maximum, maxima[i][lane_row]);
  maximum = fmaxf(maximum, 1.0e-10f);
  if (threadIdx.x < kM) activation_scale[route] = maximum / 127.0f;
  const float inverse = 127.0f / maximum;
  auto* result = q_activated + size_t(route) * inner + wave * kN;
#pragma unroll
  for (unsigned t = 0; t < slices; ++t) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const int value = __float2int_rn(activation[t][o] * inverse);
      result[t * kNTile + lane_k + 4 * o] =
          static_cast<int8_t>(min(max(value, -127), 127));
    }
  }
}

// Adjacent row tiles for one expert can consume the same gate and up weights.
template <bool Routed>
static __global__ __launch_bounds__(512) void GateQuantTwo(
    const int8_t* x, const float* input_scale, const int8_t* weights,
    const float* scales, int8_t* q_activated, float* activation_scale,
    Plan plan, unsigned top_k, unsigned hidden, unsigned inner, float limit) {
  if (blockIdx.x >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.x];
  const auto expert_end = plan.cursors[tile.expert];
  const auto expert_start = expert_end - plan.counts[tile.expert];
  if (((tile.start - expert_start) / kM) % 2 != 0) return;
  constexpr unsigned waves = 8;
  constexpr unsigned wave_width = waves * kN;
  constexpr unsigned slices = 256 / wave_width;
  const unsigned lane_row = threadIdx.x % kM;
  const unsigned lane_k = threadIdx.x / kM % 4;
  const unsigned wave = threadIdx.x / 64;
  const bool valid[2] = {lane_row < tile.count,
                         tile.start + kM + lane_row < expert_end};
  uint32_t route[2];
  const int8_t* input[2];
#pragma unroll
  for (unsigned row_tile = 0; row_tile < 2; ++row_tile) {
    route[row_tile] = valid[row_tile]
                          ? plan.routes[tile.start + row_tile * kM + lane_row]
                          : 0;
    input[row_tile] = x + size_t(route[row_tile] / top_k) * hidden;
  }
  const auto gate_row = size_t(tile.expert) * 2 * inner + wave * kN;
  const auto* gate =
      weights + gate_row * hidden + lane_row * (Routed ? 16 : hidden);
  const auto* up = gate + size_t(inner) * hidden;
  Int4 g[2][slices]{}, u[2][slices]{};
  for (unsigned k = 0; k < hidden; k += kK) {
    const unsigned offset = k + lane_k * 8;
    const Int2 a = valid[0] ? load8(input[0], offset) : Int2{};
    const Int2 b = valid[1] ? load8(input[1], offset) : Int2{};
#pragma unroll
    for (unsigned t = 0; t < slices; ++t) {
      const auto step = size_t(t) * wave_width * hidden;
      const Int2 gate_weight = load8(
          gate + step, (Routed ? (offset / 16) * 256 + (offset % 16) : offset));
      const Int2 up_weight = load8(
          up + step, (Routed ? (offset / 16) * 256 + (offset % 16) : offset));
      g[0][t] = mmac(a, gate_weight, g[0][t]);
      u[0][t] = mmac(a, up_weight, u[0][t]);
      g[1][t] = mmac(b, gate_weight, g[1][t]);
      u[1][t] = mmac(b, up_weight, u[1][t]);
    }
  }
  float activations[2][slices][4];
  __shared__ float maxima[2][waves][kM];
  constexpr uint64_t mask = 0xffffffffffffffffull;
#pragma unroll
  for (unsigned row_tile = 0; row_tile < 2; ++row_tile) {
    float maximum = 0.0f;
    const float token_scale = input_scale[route[row_tile] / top_k];
#pragma unroll
    for (unsigned t = 0; t < slices; ++t) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const unsigned channel = t * wave_width + lane_k + 4 * o;
        const auto* scale = scales + gate_row + channel;
        const float value =
            Activate<Routed>(g[row_tile][t][o], u[row_tile][t][o], token_scale,
                             *scale, scale[inner], limit);
        activations[row_tile][t][o] = value;
        maximum = fmaxf(maximum, fabsf(value));
      }
    }
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 32, 64));
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, 16, 64));
    if (lane_k == 0) maxima[row_tile][wave][lane_row] = maximum;
  }
  __syncthreads();
#pragma unroll
  for (unsigned row_tile = 0; row_tile < 2; ++row_tile) {
    if (!valid[row_tile]) continue;
    float maximum = 1.0e-10f;
#pragma unroll
    for (unsigned w = 0; w < waves; ++w)
      maximum = fmaxf(maximum, maxima[row_tile][w][lane_row]);
    if (threadIdx.x < kM) activation_scale[route[row_tile]] = maximum / 127.0f;
    const float inverse = 127.0f / maximum;
    auto* result = q_activated + size_t(route[row_tile]) * inner + wave * kN;
#pragma unroll
    for (unsigned t = 0; t < slices; ++t) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const int value = __float2int_rn(activations[row_tile][t][o] * inverse);
        result[t * wave_width + lane_k + 4 * o] =
            static_cast<int8_t>(min(max(value, -127), 127));
      }
    }
  }
}

template <bool Routed, unsigned Slices = 1, bool Coalesced = false,
          unsigned Columns = kDownColumns>
static __global__ void Down(const int8_t* activated,
                            const float* activation_scale, const float* weights,
                            const int8_t* down, const float* scales,
                            __nv_bfloat16* output, Plan plan, unsigned hidden,
                            unsigned inner, unsigned first_col) {
  if (blockIdx.x >= *plan.tile_count) return;
  const auto tile = plan.tiles[blockIdx.x];
  const unsigned lane_row = threadIdx.x % kM, lane_k = threadIdx.x / kM % 4;
  const unsigned col = blockIdx.y * Slices * kNTile + threadIdx.x / 64 * kN;
  const bool valid = lane_row < tile.count;
  const auto route = valid ? plan.routes[tile.start + lane_row] : 0;
  const auto* input = activated + size_t(route) * inner;
  const auto weight_row = size_t(tile.expert) * hidden + first_col + col;
  const auto* weight =
      down + weight_row * inner + lane_row * (Routed ? 16 : inner);
  Int4 dots[Slices]{};
  for (unsigned k = 0; k < inner; k += kK) {
    const unsigned offset = k + lane_k * 8;
    const Int2 value = valid ? load8(input, offset) : Int2{};
#pragma unroll
    for (unsigned t = 0; t < Slices; ++t)
      dots[t] = mmac(value,
                     load8(weight, (Routed ? (offset / 16) * 256 + (offset % 16)
                                           : offset) +
                                       t * kNTile * inner),
                     dots[t]);
  }
  if constexpr (Coalesced) {
    static_assert(Slices == 4);
    // Adjacent threads store adjacent hidden columns for each routed row.
    // Leave the route order seen by Combine and the BF16 conversion unchanged.
    constexpr auto width = Slices * kNTile;
    __shared__ __nv_bfloat16 results[kM][width + 2];
    const float token_scale = activation_scale[route];
    const float routing_weight = weights[route];
    using Convert = Caster<Device::Type::kHygon>;
    using deepseek_v4_w8a8_detail::ScaledDot;
#pragma unroll
    for (unsigned t = 0; t < Slices; ++t) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const unsigned channel = t * kNTile + lane_k + 4 * o;
        const float scaled = ScaledDot(dots[t][o], token_scale,
                                       scales[weight_row + channel], true);
        float value = scaled * routing_weight;
        if constexpr (!Routed) value = 0.0f + value;
        if (valid)
          results[lane_row][channel + threadIdx.x / 64 * kN] =
              Convert::template Cast<__nv_bfloat16>(value);
      }
    }
    __syncthreads();
    for (unsigned index = threadIdx.x; index < tile.count * width;
         index += blockDim.x) {
      const auto row = index / width;
      const auto channel = index % width;
      const auto destination = plan.routes[tile.start + row];
      if constexpr (Routed) {
        output[size_t(destination) * Columns + blockIdx.y * width + channel] =
            results[row][channel];
      } else {
        output[size_t(destination) * hidden + first_col + blockIdx.y * width +
               channel] = results[row][channel];
      }
    }
  } else {
    if (!valid) return;
    const float token_scale = activation_scale[route];
    const float routing_weight = weights[route];
    using Convert = Caster<Device::Type::kHygon>;
    using deepseek_v4_w8a8_detail::ScaledDot;
#pragma unroll
    for (unsigned t = 0; t < Slices; ++t) {
#pragma unroll
      for (unsigned o = 0; o < 4; ++o) {
        const unsigned channel = t * kNTile + lane_k + 4 * o;
        const float scaled = ScaledDot(dots[t][o], token_scale,
                                       scales[weight_row + channel], true);
        if constexpr (Routed) {
          output[size_t(route) * Columns + col + channel] =
              Convert::template Cast<__nv_bfloat16>(scaled * routing_weight);
        } else {
          float value = 0.0f;
          value += scaled * routing_weight;
          output[size_t(route) * hidden + first_col + col + channel] =
              Convert::template Cast<__nv_bfloat16>(value);
        }
      }
    }
  }
}

template <unsigned Columns = kDownColumns>
static __global__ void Combine(const __nv_bfloat16* partial, const int64_t* ids,
                               __nv_bfloat16* output, unsigned tokens,
                               unsigned top_k, unsigned experts,
                               unsigned hidden, unsigned first_col,
                               float routed_scale) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * Columns) return;
  const unsigned token = i / Columns, col = i % Columns;
  float value = 0.0f;
  using Convert = Caster<Device::Type::kHygon>;
  for (unsigned k = 0; k < top_k; ++k) {
    const size_t route = size_t(token) * top_k + k;
    const auto expert = ids[route];
    if (expert >= 0 && size_t(expert) < experts)
      value += Convert::template Cast<float>(partial[route * Columns + col]);
  }
  output[size_t(token) * hidden + first_col + col] =
      Convert::template Cast<__nv_bfloat16>(value * routed_scale);
}

// One CTA handles 64 rows * six routes. Prefix slots only determine
// grouping. The final ordered top-6 reduction still uses original route IDs.
static __global__ __launch_bounds__(512) void PlanTiny(const int64_t* ids,
                                                       unsigned routes,
                                                       Plan plan) {
  __shared__ uint32_t starts[256], rows_total, tiles_total;
  const unsigned i = threadIdx.x;
  if (i < 256) starts[i] = 0;
  if (i == 0) rows_total = tiles_total = 0;
  __syncthreads();
  const auto expert = i < routes ? ids[i] : int64_t(-1);
  const bool valid = uint64_t(expert) < 256;
  unsigned local = 0;
  if (valid) local = atomicAdd(&starts[unsigned(expert)], 1u);
  __syncthreads();
  if (i < 256) {
    const unsigned n = starts[i];
    if (n) {
      const unsigned first = atomicAdd(&rows_total, n);
      const unsigned nt = (n + 15) >> 4;
      const unsigned idx = atomicAdd(&tiles_total, nt);
      starts[i] = first;
      for (unsigned t = 0; t < nt; ++t)
        plan.tiles[idx + t] = {i, first + 16 * t, min(16u, n - 16 * t)};
    }
  }
  __syncthreads();
  if (i == 0) *plan.tile_count = tiles_total;
  if (valid) plan.routes[starts[unsigned(expert)] + local] = i;
}

// Each 16-byte load covers two MMAC K slices. The lane-wise permutation
// of the K dimension is identical for both operands. Accumulation is int32.
struct alignas(8) Two8 {
  Int2 lo;
  Int2 hi;
};
static __device__ __forceinline__ Two8 v16(const int8_t* x) {
  Two8 out;
  __builtin_memcpy(&out, x, 16);
  return out;
}
static __device__ __forceinline__ Int4 mac64(Two8 a, Two8 b, Int4 sum) {
  return mmac(a.hi, b.hi, mmac(a.lo, b.lo, sum));
}

template <bool Routed, unsigned Waves, unsigned Mode = 0>
static __global__ __launch_bounds__(512) void TinyGate(
    const int8_t* __restrict__ x, const float* __restrict__ input_scale,
    const int8_t* __restrict__ weights, const float* __restrict__ scales,
    float* __restrict__ activated, Plan plan, const int64_t* ids,
    unsigned tokens, float limit) {
  const unsigned tile_id = (Mode & 1) ? blockIdx.y : blockIdx.x;
  const unsigned col_id = (Mode & 1) ? blockIdx.x : blockIdx.y;
  constexpr unsigned wave_cols = Routed ? Waves * 16 : 16;
  const unsigned wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const unsigned lane_row = lane % 16, lane_k = lane / 16;
  unsigned col = col_id * wave_cols;
  unsigned k0 = lane_k * 16;
  constexpr unsigned step = Routed ? 64 : Waves * 64;
  unsigned r = tile_id * 16 + lane_row, expert = 0;
  bool valid;
  if constexpr (Routed) {
    if (tile_id >= *plan.tile_count) return;
    const Tile tile = plan.tiles[tile_id];
    expert = tile.expert;
    valid = lane_row < tile.count;
    r = valid ? plan.routes[tile.start + lane_row] : 0;
    col += wave * 16;
  } else {
    valid = r < tokens;
    k0 += wave * 64;
  }
  const unsigned token = Routed ? r / 6 : (valid ? r : 0);
  const int8_t* input = x + token * 4096 + k0;
  const unsigned row = expert * 512 + col;
  const int8_t* gate = weights + row * 4096 + lane_row * (Routed ? 16 : 4096) +
                       k0 * (Routed ? 16 : 1);
  const int8_t* up = gate + 256 * 4096;
  Int4 g{}, u{};
  constexpr unsigned unroll_factor = Mode & 4 ? 8 : 4;
#pragma unroll unroll_factor
  for (unsigned i = 0; i < 4096; i += step) {
    const Two8 a = (valid || (Mode & 2)) ? v16(input + i) : Two8{};
    g = mac64(a, v16(gate + i * (Routed ? 16 : 1)), g);
    u = mac64(a, v16(up + i * (Routed ? 16 : 1)), u);
  }
  // For the shared expert, parallelize along K rather than launching
  // only four blocks per tile. One reduction, no temporary global tensors.
  if constexpr (!Routed) {
    __shared__ Int4 ps[2][Waves][64];
    ps[0][wave][lane] = g;
    ps[1][wave][lane] = u;
    __syncthreads();
    if (wave != 0) return;
#pragma unroll
    for (unsigned i = 1; i < Waves; ++i) {
      g += ps[0][i][lane];
      u += ps[1][i][lane];
    }
  }
  if (!valid) return;
  const float sx = input_scale[token];
#pragma unroll
  for (unsigned o = 0; o < 4; ++o) {
    const unsigned c = lane_k + o * 4;
    float z;
    if constexpr (Routed) {
      z = Activate<true>(g[o], u[o], sx, scales[row + c], scales[row + c + 256],
                         limit);
    } else {
      z = ids[r] != 0
              ? 0.f
              : Activate<false>(g[o], u[o], sx, scales[row + c],
                                scales[row + c + 256], limit, tokens > 16);
    }
    activated[r * 256 + col + c] = z;
  }
}

template <bool Routed, unsigned Slices, unsigned Mode = 0>
static __global__ void TinyDown(const int8_t* __restrict__ qa,
                                const float* __restrict__ activation_scale,
                                const float* __restrict__ route_weights,
                                const int8_t* __restrict__ down,
                                const float* __restrict__ scales,
                                __nv_bfloat16* output, Plan plan,
                                const int64_t* ids, unsigned tokens) {
  const unsigned tile_id = (Mode & 1) ? blockIdx.y : blockIdx.x;
  const unsigned col_id = (Mode & 1) ? blockIdx.x : blockIdx.y;
  const unsigned j = threadIdx.x, lane_row = j % 16, lane_k = j / 16 % 4;
  const unsigned col = col_id * (Slices * 64) + j / 64 * 16;
  unsigned r = tile_id * 16 + lane_row, expert = 0;
  bool valid;
  if constexpr (Routed) {
    if (tile_id >= *plan.tile_count) return;
    const Tile tile = plan.tiles[tile_id];
    expert = tile.expert;
    valid = lane_row < tile.count;
    r = valid ? plan.routes[tile.start + lane_row] : 0;
  } else
    valid = r < tokens;
  const unsigned row = expert * 4096 + col;
  const int8_t* weight = down + row * 256 + lane_row * (Routed ? 16 : 256);
  const int8_t* act = qa + (valid ? r : 0) * 256;
  Int4 dots[Slices]{};
#pragma unroll
  for (unsigned k = 0; k < 256; k += 64) {
    const unsigned off = k + lane_k * 16;
    const Two8 a = (valid || (Mode & 2)) ? v16(act + off) : Two8{};
#pragma unroll
    for (unsigned t = 0; t < Slices; ++t)
      dots[t] = mac64(a, v16(weight + off * (Routed ? 16 : 1) + t * (64 * 256)),
                      dots[t]);
  }
  if (!valid) return;
  using Convert = Caster<Device::Type::kHygon>;
  using deepseek_v4_w8a8_detail::ScaledDot;
  const float s = activation_scale[r], rw = route_weights[r];
#pragma unroll
  for (unsigned t = 0; t < Slices; ++t) {
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const unsigned c = t * 64 + lane_k + 4 * o;
      const float dot =
          ScaledDot(dots[t][o], s, scales[row + c], Routed || tokens > 16);
      float y = dot * rw;
      if constexpr (!Routed) y = ids[r] != 0 ? 0.f : 0.f + y;
      output[r * 4096 + col + c] = Convert::template Cast<__nv_bfloat16>(y);
    }
  }
}

// The model owns both buffers.  Registration spans precisely their model
// lifetime. An inline function shares the registry across dispatch translation
// units. mode==0: query, 1: prepare, 2: unregister.  Error means model loading
// must abort.
static __global__ void PermutePanel(const Int4* source, Int4* dest,
                                    unsigned k16) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned src =
      (i / (k16 * 16)) * (k16 * 16) + (i % 16) * k16 + (i / 16) % k16;
  dest[i] = source[src];
}
inline int panel_registry(int mode, const void* gate, const void* down,
                          void* scratch, void* stream_handle) {
  struct Records {
    std::mutex lock;
    std::unordered_map<const void*, const void*> pairs;
  };
  static auto* const records = new Records;
  {
    std::lock_guard<std::mutex> guard(records->lock);
    if (auto it = records->pairs.find(gate); it != records->pairs.end()) {
      if (it->second != down) return -1;
      if (mode == 2) records->pairs.erase(it);
      return mode == 1 ? -2 : 1;
    }
    if (mode != 1) return 0;
  }
  if (!gate || !down || !scratch ||
      ((uintptr_t(gate) | uintptr_t(down) | uintptr_t(scratch)) & 15u))
    return -3;
  constexpr unsigned bytes = 8 * 1024 * 1024;
  const auto stream = static_cast<cudaStream_t>(stream_handle);
  for (int matrix = 0; matrix < 2; ++matrix) {
    auto* w = static_cast<Int4*>(const_cast<void*>(matrix ? down : gate));
    const unsigned k16 = matrix ? 16 : 256;
    for (unsigned b = 0; b < (matrix ? 32 : 64); ++b) {
      auto* chunk = w + b * (bytes / 16);
      PermutePanel<<<bytes / (16 * 256), 256, 0, stream>>>(
          chunk, static_cast<Int4*>(scratch), k16);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(chunk, scratch, bytes, cudaMemcpyDeviceToDevice,
                          stream) != cudaSuccess)
        return -4;
    }
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -5;
  std::lock_guard<std::mutex> guard(records->lock);
  return records->pairs.emplace(gate, down).second ? 0 : -6;
}

// The stream owns the grouping buffers. The FP32 activation range is
// reused for 512 BF16 down values per route after gate and quantization.
inline void run(cudaStream_t stream, const __nv_bfloat16* input,
                const int64_t* ids, const float* route_weights,
                const int8_t* gate, const float* gate_scales,
                const int8_t* down, const float* down_scales,
                __nv_bfloat16* output, float* activations, float* input_scale,
                float* activation_scale, int8_t* q_input, int8_t* q_activated,
                Plan plan, unsigned tokens, unsigned top_k, unsigned experts,
                unsigned hidden, unsigned inner, float limit, bool routed,
                float routed_scale) {
  const auto routes = tokens * top_k;

  if (tokens <= 64 && wide_decode_enabled(tokens) && tiny_enabled(routed)) {
    if (routed) {
      PlanTiny<<<1, 512, 0, stream>>>(ids, routes, plan);
      if (cudaMemsetAsync(activations, 0, size_t(routes) * 256 * sizeof(float),
                          stream) != cudaSuccess)
        throw std::runtime_error(
            "DeepSeek V4 grouped expert activation reset failed");
    }
    expert_wave::Quant<__nv_bfloat16>
        <<<tokens, 256, 0, stream>>>(input, q_input, input_scale, tokens, 4096);
    const unsigned tiles =
        routed ? (routes < max_tiles(routes, experts)
                      ? routes
                      : static_cast<unsigned>(max_tiles(routes, experts)))
               : (tokens + 15) / 16;
    if (routed) {
      const dim3 grid(8, tiles);
      TinyGate<true, 2, 1><<<grid, 128, 0, stream>>>(q_input, input_scale, gate,
                                                     gate_scales, activations,
                                                     plan, ids, tokens, limit);
    } else {
      const dim3 grid(tiles, 16);
      TinyGate<false, 8><<<grid, 512, 0, stream>>>(q_input, input_scale, gate,
                                                   gate_scales, activations,
                                                   plan, ids, tokens, limit);
    }
    expert_wave::Quant<float><<<routes, 256, 0, stream>>>(
        activations, q_activated, activation_scale, routes, 256);
    if (routed) {
      auto* partial = reinterpret_cast<__nv_bfloat16*>(
          plan.tiles + max_tiles(routes, experts));
      const dim3 grid(16, tiles);
      TinyDown<true, 4, 1><<<grid, 256, 0, stream>>>(
          q_activated, activation_scale, route_weights, down, down_scales,
          partial, plan, ids, tokens);
      Combine<4096><<<tokens * 16, 256, 0, stream>>>(
          partial, ids, output, tokens, 6, 256, 4096, 0, routed_scale);
    } else {
      const dim3 grid(tiles, 64);
      TinyDown<false, 1><<<grid, 256, 0, stream>>>(
          q_activated, activation_scale, route_weights, down, down_scales,
          output, plan, ids, tokens);
    }
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 tiny packed experts launch failed");
    return;
  }
  if (make_plan(stream, ids, routes, experts, plan) != cudaSuccess)
    throw std::runtime_error("DeepSeek V4 grouped expert planning failed");

  expert_wave::Quant<__nv_bfloat16><<<tokens, kThreads, 0, stream>>>(
      input, q_input, input_scale, tokens, hidden);
  const auto tiles = static_cast<unsigned>(max_tiles(routes, experts));
  // A wide decode pack already exposes parallelism across its active experts.
  // Use the fused gate/quantization and wider down tiles for that path as well.
  const bool wide = tokens >= 2048 || wide_decode_enabled(tokens);
  if (wide && tokens > 64) {
    const char* paired_gate = std::getenv("INFINIOPS_DSV4_EXPERT_PAIRED_GATE");
    const bool pair =
        paired_gate && paired_gate[0] == '1' && paired_gate[1] == '\0';
    if (routed && pair && tokens >= 4096 && hidden == 4096 && inner == 256 &&
        top_k == 6)
      GateQuantTwo<true><<<tiles, 512, 0, stream>>>(
          q_input, input_scale, gate, gate_scales, q_activated,
          activation_scale, plan, top_k, hidden, inner, limit);
    else if (routed)
      GateQuant<true><<<tiles, kThreads, 0, stream>>>(
          q_input, input_scale, gate, gate_scales, q_activated,
          activation_scale, plan, top_k, hidden, inner, limit);
    else
      GateQuant<false><<<tiles, kThreads, 0, stream>>>(
          q_input, input_scale, gate, gate_scales, q_activated,
          activation_scale, plan, top_k, hidden, inner, limit);
  } else {
    if (cudaMemsetAsync(activations, 0, size_t(routes) * inner * sizeof(float),
                        stream) != cudaSuccess)
      throw std::runtime_error(
          "DeepSeek V4 grouped expert activation reset failed");
    const dim3 gate_grid(tiles, inner / kNTile);
    if (routed)
      Gate<true><<<gate_grid, kThreads, 0, stream>>>(
          q_input, input_scale, gate, gate_scales, activations, plan, top_k,
          hidden, inner, limit);
    else
      Gate<false><<<gate_grid, kThreads, 0, stream>>>(
          q_input, input_scale, gate, gate_scales, activations, plan, top_k,
          hidden, inner, limit);
    expert_wave::Quant<float><<<routes, kThreads, 0, stream>>>(
        activations, q_activated, activation_scale, routes, inner);
  }
  constexpr unsigned wide_tiles = 4;
  const char* write_mode = std::getenv("INFINIOPS_DSV4_EXPERT_COALESCED_WRITE");
  const bool coalesced =
      write_mode && write_mode[0] == '1' && write_mode[1] == '\0';
  const auto routed_wide =
      coalesced ? Down<true, wide_tiles, true> : Down<true, wide_tiles>;
  const auto shared_wide =
      coalesced ? Down<false, wide_tiles, true> : Down<false, wide_tiles>;
  const auto down_tile_width = kNTile * (wide ? wide_tiles : 1);
  // For decode, use one workspace-backed down projection and one ordered
  // reduction across all experts, instead of 8 down/reduce pairs.
  if (routed && wide_decode_enabled(tokens)) {
    constexpr unsigned columns = 4096;
    auto* partial = reinterpret_cast<__nv_bfloat16*>(
        plan.tiles + max_tiles(routes, experts));
    const dim3 grid(tiles, columns / (kNTile * wide_tiles));
    Down<true, wide_tiles, true, columns><<<grid, kThreads, 0, stream>>>(
        q_activated, activation_scale, route_weights, down, down_scales,
        partial, plan, hidden, inner, 0);
    Combine<columns>
        <<<(tokens * columns + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            partial, ids, output, tokens, top_k, experts, hidden, 0,
            routed_scale);
  } else if (routed) {
    const dim3 down_grid(tiles, kDownColumns / down_tile_width);
    auto* partial = reinterpret_cast<__nv_bfloat16*>(activations);
    const auto combine_grid = (tokens * kDownColumns + kThreads - 1) / kThreads;
    for (unsigned first = 0; first < hidden; first += kDownColumns) {
      if (wide)
        routed_wide<<<down_grid, kThreads, 0, stream>>>(
            q_activated, activation_scale, route_weights, down, down_scales,
            partial, plan, hidden, inner, first);
      else
        Down<true><<<down_grid, kThreads, 0, stream>>>(
            q_activated, activation_scale, route_weights, down, down_scales,
            partial, plan, hidden, inner, first);
      Combine<><<<combine_grid, kThreads, 0, stream>>>(
          partial, ids, output, tokens, top_k, experts, hidden, first,
          routed_scale);
    }
  } else {
    if (cudaMemsetAsync(output, 0,
                        size_t(tokens) * hidden * sizeof(__nv_bfloat16),
                        stream) != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 shared expert output reset failed");
    const dim3 down_grid(tiles, hidden / down_tile_width);
    if (wide)
      shared_wide<<<down_grid, kThreads, 0, stream>>>(
          q_activated, activation_scale, route_weights, down, down_scales,
          output, plan, hidden, inner, 0);
    else
      Down<false><<<down_grid, kThreads, 0, stream>>>(
          q_activated, activation_scale, route_weights, down, down_scales,
          output, plan, hidden, inner, 0);
  }
  if (cudaGetLastError() != cudaSuccess)
    throw std::runtime_error("DeepSeek V4 grouped expert launch failed");
}

}  // namespace infini::ops::expert_pack
