#pragma once
#include <algorithm>
#include <climits>
#include <type_traits>

#include "base/moe_compute_common.h"
#include "base/moe_w8_a8.h"
#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/blas.h"
#include "native/cuda/iluvatar/quantize_w8a8.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/moe_fused_dense/kernel.cuh"
#include "native/cuda/ops/per_channel_quant_i8/kernel.cuh"

#if defined(__IXCC__)
#include "native/cuda/iluvatar/ops/moe_w8_a8/grouped.cuh"
#endif

namespace infini::ops {
namespace iluvatar_i8 {

#if defined(__IXCC__)
// Sort a small decode batch into exact expert buckets.  Unlike the block
// aligned route permutation, this layout is directly consumable by cuinfer's
// INT8 custom GEMM and keeps an inverse map for the final weighted reduction.
static __global__ void SortRoutesCompact(int* sorted_pairs, int* permutation,
                                         int* counts, int* offsets,
                                         const int* ids, int pairs,
                                         int experts) {
  __shared__ int local_counts[256];
  __shared__ int positions[256];
  const int lane = threadIdx.x;
  for (int i = lane; i <= experts; i += blockDim.x) {
    local_counts[i] = 0;
    positions[i] = 0;
  }
  __syncthreads();
  for (int pair = lane; pair < pairs; pair += blockDim.x) {
    const int expert = ids[pair];
    if (expert >= 0 && expert < experts)
      atomicAdd(local_counts + expert, 1);
  }
  __syncthreads();
  if (lane == 0) {
    offsets[0] = 0;
    for (int expert = 0; expert < experts; ++expert)
      offsets[expert + 1] = offsets[expert] + local_counts[expert];
    for (int expert = 0; expert <= experts; ++expert)
      counts[expert] = local_counts[expert];
  }
  __syncthreads();
  for (int pair = lane; pair < pairs; pair += blockDim.x) {
    const int expert = ids[pair];
    if (expert >= 0 && expert < experts) {
      const int row = offsets[expert] + atomicAdd(positions + expert, 1);
      sorted_pairs[row] = pair;
      permutation[pair] = row;
    }
  }
}

static __global__ void PackSortedInt8Rows(const int8_t* input,
                                          const float* input_scale,
                                          const int* sorted_pairs,
                                          int8_t* compact, float* compact_scale,
                                          int pairs, int topk, int width) {
  const int row = blockIdx.x;
  if (row >= pairs) return;
  const int pair = sorted_pairs[row];
  if (pair < 0 || pair >= pairs) return;
  const int token = pair / topk;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    compact[row * width + i] = input[token * width + i];
  if (threadIdx.x == 0) compact_scale[row] = input_scale[token];
}

template <typename T>
static __global__ void QuantizeSortedRows(const T* input,
                                          const int* sorted_pairs,
                                          int8_t* compact, float* compact_scale,
                                          int pairs, int topk, int width) {
  const int row = blockIdx.x;
  if (row >= pairs) return;
  const int pair = sorted_pairs[row];
  if (pair < 0 || pair >= pairs) return;
  const int token = pair / topk;
  // Offset both pointers so QuantizeRow writes source token `token` to
  // compact destination row `row` without an intermediate token-order buffer.
  QuantizeRow<false>(input + token * width, compact + row * width,
                     compact_scale, width, 0);
}

static __global__ void CombineSortedRoutes(__nv_bfloat16* out,
                                           const __nv_bfloat16* down,
                                           const int* permutation,
                                           const float* weights, int tokens,
                                           int topk, int hidden) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    float sum = 0.f;
#pragma unroll
    for (int route = 0; route < 8; ++route) {
      if (route >= topk) break;
      const int pair = token * topk + route;
      const int row = permutation[pair];
      if (row >= 0)
        sum += weights[pair] * __bfloat162float(down[row * hidden + col]);
    }
    out[token * hidden + col] = __float2bfloat16(sum);
  }
}

static __global__ void CombineSortedRoutesPacked(
    __nv_bfloat16* out, const __nv_bfloat16* down, const int* permutation,
    const float* weights, int tokens, int topk, int hidden) {
  const int token = blockIdx.x;
  if (token >= tokens) return;
  const int packed_hidden = hidden / 2;
  for (int packed = threadIdx.x; packed < packed_hidden;
       packed += blockDim.x) {
    const int col = packed * 2;
    float sum0 = 0.f;
    float sum1 = 0.f;
#pragma unroll
    for (int route = 0; route < 8; ++route) {
      if (route >= topk) break;
      const int pair = token * topk + route;
      const int row = permutation[pair];
      if (row >= 0) {
        const __nv_bfloat16* src = down + row * hidden + col;
        const float weight = weights[pair];
        sum0 += __bfloat162float(src[0]) * weight;
        sum1 += __bfloat162float(src[1]) * weight;
      }
    }
    __nv_bfloat16* dst = out + token * hidden + col;
    dst[0] = __float2bfloat16(sum0);
    dst[1] = __float2bfloat16(sum1);
  }
}

// Each lane transposes a 4 x 4 weight tile. A wider block reads 32
// adjacent bytes per weight row for the 4096 x 192 gate projection.
template <int Columns>
static __global__ void GateUp(__nv_bfloat16* out, const int8_t* x,
                              const float* sx, const int8_t* w, const float* sw,
                              const int* ids, int experts, int width,
                              int cols, int routes_per_input) {
  const int tiles = cols / Columns;
  const int pair = blockIdx.x / tiles;
  const int col = blockIdx.x % tiles * Columns;
  const int row = pair / routes_per_input;
  const int tid = threadIdx.x;
  const int e = ids[pair];
  if (e < 0 || e >= experts) {
    if (tid < Columns) out[pair * cols + col + tid] = __float2bfloat16(0.f);
    return;
  }

  constexpr int groups = Columns / 4;
  const int group = tid % groups * 4, part = tid / groups;
  const auto* weight = w + size_t(e) * width * cols + col + group;
  int sum[4] = {};
  for (int start = 0; start < width; start += 1024) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = start + j * 256 + part * 4;
      const int v = *reinterpret_cast<const int*>(x + row * width + k);
      const auto* row = weight + size_t(k) * cols;
      const int a = *reinterpret_cast<const int*>(row);
      const int b = *reinterpret_cast<const int*>(row + cols);
      const int c = *reinterpret_cast<const int*>(row + 2 * cols);
      const int d = *reinterpret_cast<const int*>(row + 3 * cols);
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int mask = i ? 0x7362 : 0x5140;
        const int ab = __byte_perm(a, b, mask);
        const int cd = __byte_perm(c, d, mask);
        sum[i] = __dp4a(v, int(__byte_perm(ab, cd, 0x5410)), sum[i]);
        sum[i + 1] = __dp4a(v, int(__byte_perm(ab, cd, 0x7632)), sum[i + 1]);
      }
    }
  }

  // Redistribute 64 K partials per column to one 16-lane subgroup.
  // Choose padding so adjacent column groups hit disjoint banks.
  __shared__ int partial[Columns][64 + 32 / Columns];
#pragma unroll
  for (int i = 0; i < 4; ++i) partial[group + i][part] = sum[i];
  __syncthreads();
  const int lane = tid % 16, channel = tid / 16;
  int dot = 0;
#pragma unroll
  for (int i = 0; i < 64; i += 16) dot += partial[channel][lane + i];
  for (int step = 8; step; step /= 2)
    dot += __shfl_down_sync(0xffffffff, dot, step, 16);
  if (!lane) {
    const int index = col + channel;
    const float scale = sw[size_t(e) * cols + index];
    const float first = float(dot) * scale;
    const float y =
        isfinite(first) ? first * sx[row] : float(dot) * (sx[row] * scale);
    out[pair * cols + index] = __float2bfloat16(y);
  }
}

// Fuse the short-K down projection and top-k reduction for a small batch.
// Each block computes one 32-column tile for one token. Eight warps evaluate
// the routes in parallel and the first warp applies routing weights directly
// to the BF16 output, removing the intermediate down matrix and Combine pass.
static __global__ void DownCombineBatch(__nv_bfloat16* out, const int8_t* x,
                                        const float* sx, const int8_t* w,
                                        const float* sw, const int* ids,
                                        const float* weights, int experts,
                                        int tokens) {
  constexpr int cols = 4096, width = 96, topk = 8;
  __shared__ float values[topk][32];
  const int tile = blockIdx.x % (cols / 32);
  const int token = blockIdx.x / (cols / 32);
  if (token >= tokens) return;
  const int route = threadIdx.y, lane = threadIdx.x;
  const int col = tile * 32 + lane;
  const int pair = token * topk + route;
  const int e = ids[pair];
  float value = 0.f;
  if (e >= 0 && e < experts) {
    const auto* row = w + size_t(e) * width * cols + col;
    int sum = 0;
#pragma unroll 16
    for (int i = 0; i < width; ++i)
      sum += int(x[pair * width + i]) * int(row[i * cols]);
    const float scale = sw[size_t(e) * cols + col];
    const float first = float(sum) * scale;
    const float y = isfinite(first) ? first * sx[pair]
                                    : float(sum) * (sx[pair] * scale);
    value = __bfloat162float(__float2bfloat16(y));
  }
  values[route][lane] = value;
  __syncthreads();
  if (!route) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < topk; ++j)
      sum += weights[pair - route + j] * values[j][lane];
    out[token * cols + col] = __float2bfloat16(sum);
  }
}

// One warp per route. Keep the original BF16 projection boundary and
// accumulate routes in order, including masked and repeated experts.
static __global__ void DownCombine(__nv_bfloat16* out, const int8_t* x,
                                   const float* sx, const int8_t* w,
                                   const float* sw, const int* ids,
                                   const float* weights, int experts) {
  constexpr int cols = 4096, width = 96, topk = 8;
  __shared__ float values[topk][32];
  const int route = threadIdx.y, lane = threadIdx.x;
  const int col = blockIdx.x * 32 + lane;
  const int e = ids[route];
  float value = 0.f;
  if (e >= 0 && e < experts) {
    const auto* row = w + size_t(e) * width * cols + col;
    int sum = 0;
#pragma unroll 16
    for (int i = 0; i < width; ++i)
      sum += int(x[route * width + i]) * int(row[i * cols]);
    const float scale = sw[size_t(e) * cols + col];
    const float first = float(sum) * scale;
    const float y =
        isfinite(first) ? first * sx[route] : float(sum) * (sx[route] * scale);
    value = __bfloat162float(__float2bfloat16(y));
  }
  values[route][lane] = value;
  __syncthreads();
  if (!route) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < topk; ++j) sum += weights[j] * values[j][lane];
    out[col] = __float2bfloat16(sum);
  }
}
#endif

// One block per routed row and 64 output channels. Both projections use
// [expert, input, output] storage. The first shares x across top-k routes.
template <typename T>
__global__ void Project(T* out, const int8_t* x, const float* sx,
                        const int8_t* w, const float* sw, const int* ids,
                        int experts, int routes_per_input, int width, int cols,
                        bool single) {
  __shared__ int partial[4][64];
  const int tiles = (cols + 63) / 64;
  const int pair = blockIdx.x / tiles;
  const int col = blockIdx.x % tiles * 64 + threadIdx.x;
  const int e = ids[pair];
  const int row = pair / routes_per_input;
  if (e < 0 || e >= experts) {
    if (threadIdx.y == 0 && col < cols)
      out[pair * cols + col] =
          Caster<Device::Type::kIluvatar>::template Cast<T>(0.f);
    return;
  }
  int sum = 0;
  if (col < cols) {
    // Share one 64-bit weight base across eight independent loads per lane.
    int k = threadIdx.y;
    for (; k + 28 < width; k += 32) {
      const auto* base = w + (size_t(e) * width + k) * cols + col;
#pragma unroll
      for (int j = 0; j < 32; j += 4)
        sum += int(x[row * width + k + j]) * int(base[j * cols]);
    }
    for (; k < width; k += 4)
      sum += int(x[row * width + k]) *
             int(w[(size_t(e) * width + k) * cols + col]);
  }
  partial[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y == 0 && col < cols) {
    for (int j = 1; j < 4; ++j) sum += partial[j][threadIdx.x];
    // The single-token GEMV epilogue applies the weight scale first.
    const float weight_scale = sw[size_t(e) * cols + col];
    float y;
    if constexpr (std::is_same_v<T, half>) {
      y = float(sum) * (sx[row] * weight_scale);
    } else {
      const float first = float(sum) * (single ? weight_scale : sx[row]);
      // A small second scale can bring an overflowing partial product
      // back into range. Keep the usual rounding order for finite values.
      y = isfinite(first) ? first * (single ? sx[row] : weight_scale)
                          : float(sum) * (sx[row] * weight_scale);
    }
    out[pair * cols + col] =
        Caster<Device::Type::kIluvatar>::template Cast<T>(y);
  }
}

template <typename T>
__global__ void Combine(T* out, const T* down, const float* weights, int topk,
                        int hidden) {
  constexpr auto dev = Device::Type::kIluvatar;
  for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
    float sum = 0.f;
    for (int j = 0; j < topk; ++j) {
      const int pair = blockIdx.x * topk + j;
      sum += weights[pair] *
             Caster<dev>::template Cast<float>(down[pair * hidden + col]);
    }
    out[blockIdx.x * hidden + col] = Caster<dev>::template Cast<T>(sum);
  }
}

}  // namespace iluvatar_i8

template <>
class Operator<MoeW8A8, Device::Type::kIluvatar, 0> : public MoeW8A8 {
  std::vector<Tensor> metadata_;
  size_t bytes_;
  int capacity_ = 0;
  int compact_workspace_ = 0;

 public:
  Operator(Tensor out, Tensor x, Tensor w13, Tensor w2, Tensor s13, Tensor s2,
           Tensor weights, Tensor ids)
      : MoeW8A8(out, x, w13, w2, s13, s2, weights, ids),
        metadata_{out, x, w13, w2, s13, s2, weights, ids} {
    using namespace moe_detail;
    Require(out.device().type() == Device::Type::kIluvatar &&
            Reduced(x.dtype()) && out.dtype() == x.dtype() && x.ndim() == 2 &&
            out.shape() == x.shape() && w13.dtype() == DataType::kInt8 &&
            w2.dtype() == DataType::kInt8 && w2.ndim() == 3 &&
            s13.dtype() == DataType::kFloat32 &&
            s2.dtype() == DataType::kFloat32 &&
            weights.dtype() == DataType::kFloat32 && ids.ndim() == 2 &&
            ids.dtype() == DataType::kInt32 && ids.size(0) == x.size(0) &&
            weights.shape() == ids.shape());
    const size_t m = x.size(0), h = x.size(1), e = w2.size(0), p = w2.size(1),
                 k = ids.size(1);
    Require(m && h && p && k && k <= e && h <= INT_MAX / 16384 &&
            p <= INT_MAX / 16384 && w2.size(2) == h &&
            w13.shape() == Tensor::Shape{e, h, 2 * p} &&
            s13.shape() == Tensor::Shape{e, 2 * p, 1} &&
            s2.shape() == Tensor::Shape{e, h, 1});
    Bound(e);
    const size_t pairs = Product(m, k);
    Bound(Product(pairs, 2 * p));
    Bound(Product(pairs, h));
    const size_t fp16_act = x.dtype() == DataType::kFloat16 ? p : 0;
    bytes_ = sizeof(float) * (m + pairs) + 2 * pairs * (2 * p + h + fp16_act) +
             m * h + pairs * p;
#if defined(__IXCC__)
    if (!fp16_act) capacity_ = iluvatar_i8::GroupCapacity(m, pairs, e, h, p);
    if (!fp16_act && m <= 16 && e <= 255)
      compact_workspace_ = 2 * pairs + 2 * (e + 1);
#endif
  }

  size_t workspace_size_in_bytes() const override {
    return bytes_ + sizeof(int) * std::max(capacity_, compact_workspace_);
  }
  bool capture_safe() const override { return true; }

  void operator()(Tensor out, Tensor x, Tensor w13, Tensor w2, Tensor s13,
                  Tensor s2, Tensor weights, Tensor ids) const override {
    const std::vector<Tensor> args{out, x, w13, w2, s13, s2, weights, ids};
    moe_detail::Same(args, metadata_);
    moe_detail::Views(args, 1);
    // The route permutation is optional for callers with the original buffer.
    const bool grouped =
        capacity_ && workspace_size_in_bytes_ >= workspace_size_in_bytes() &&
        reinterpret_cast<uintptr_t>(w13.data()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w2.data()) % 16 == 0;
    const bool compact_w8 = !grouped && compact_workspace_ &&
                            x.dtype() == DataType::kBFloat16;
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_,
                          grouped ? workspace_size_in_bytes() : bytes_, args);
    int device = -1;
    moe_detail::Require(cudaGetDevice(&device) == cudaSuccess &&
                        device == out.device().index());
    const int m = x.size(0), h = x.size(1), e = w2.size(0), p = w2.size(1),
              k = ids.size(1), pairs = m * k;
    auto stream = static_cast<cudaStream_t>(stream_);
    auto routes = static_cast<const int*>(ids.data());
    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(x.dtype())},
        [&](auto tag) {
          constexpr auto dev = Device::Type::kIluvatar;
          using T = TypeMapType<dev, ListGet<0>(tag)>;
          auto sx = static_cast<float*>(workspace_);
          auto sa = sx + m;
          auto gate = reinterpret_cast<T*>(sa + pairs);
          constexpr bool fp16 = std::is_same_v<T, half>;
          auto act = gate + pairs * (2 * p);
          auto down = act + (fp16 ? pairs * p : 0);
          auto qx = reinterpret_cast<int8_t*>(down + pairs * h);
          auto qa = qx + m * h;
          auto compact_ints = reinterpret_cast<int*>(qa + pairs * p);
          auto sorted_pairs = compact_ints;
          auto permutation = sorted_pairs + pairs;
          auto route_counts = permutation + pairs;
          auto route_offsets = route_counts + e + 1;
          if constexpr (fp16) {
            per_channel_i8_detail::
                Kernel<<<std::min(m, 65535), 256, 0, stream>>>(
                    static_cast<const T*>(x.data()), qx, sx, m, h);
          } else if (!compact_w8) {
            iluvatar_i8::Quantize<false><<<m, 256, 0, stream>>>(
                static_cast<const T*>(x.data()), qx, sx, h);
          }
#if defined(__IXCC__)
          int* order = nullptr;
          if (grouped) {
            order = reinterpret_cast<int*>(qa + pairs * p);
            iluvatar_i8::GroupRoutes<<<1, 256, 0, stream>>>(
                order, routes, pairs, e, capacity_);
          }
          if (compact_w8) {
            iluvatar_i8::SortRoutesCompact<<<1, 256, 0, stream>>>(
                sorted_pairs, permutation, route_counts, route_offsets, routes,
                pairs, e);
            iluvatar_i8::QuantizeSortedRows<T><<<pairs, 256, 0, stream>>>(
                static_cast<const T*>(x.data()), sorted_pairs,
                reinterpret_cast<int8_t*>(down), sa, pairs, k, h);
          }
#endif
          // cuinfer consumes the compact expert histogram from device memory.
          // Keep only a small host vector for the API's expert-count extent.
          // The old implementation copied this histogram back and synchronized
          // once or twice per layer.
          std::vector<int> compact_host_counts;
#if defined(__IXCC__)
          if (compact_w8) compact_host_counts.resize(e, 0);
#endif
          auto project = [&](T* dst, const int8_t* input, const float* scale,
                             const Tensor& weight, const Tensor& sw, int repeat,
                             int width, int cols) {
            const auto* w = static_cast<const int8_t*>(weight.data());
            const auto* ws = static_cast<const float*>(sw.data());
#if defined(__IXCC__)
            if constexpr (!fp16) {
              if (!compact_w8 && m <= 16 && dst == gate && width % 1024 == 0 &&
                  cols % 16 == 0 && reinterpret_cast<uintptr_t>(w) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(input) % 4 == 0) {
                if (width == 4096 && cols == 192)
                  iluvatar_i8::GateUp<32><<<pairs * 6, 512, 0, stream>>>(
                      gate, input, scale, w, ws, routes, e, width, cols, k);
                else
                  iluvatar_i8::GateUp<16>
                      <<<pairs*(cols / 16), 256, 0, stream>>>(
                          gate, input, scale, w, ws, routes, e, width, cols,
                          k);
                return;
              }
              if (order) {
                dim3 grid(cols / 64, capacity_ / 16);
                if (dst == gate && width == 4096 && cols == 192 && m >= 1024)
                  iluvatar_i8::GroupedProject<1, 4><<<grid, 64, 0, stream>>>(
                      dst, input, scale, w, ws, routes, order, e, repeat, width,
                      cols);
                else if (dst == down && width == 96 && cols == 4096 &&
                         m >= 1024)
                  iluvatar_i8::GroupedProject<1, 4, 1><<<grid, 64, 0, stream>>>(
                      dst, input, scale, w, ws, routes, order, e, repeat, width,
                      cols);
                else if (width >= 1024 && width % 512 == 0)
                  iluvatar_i8::GroupedProject<4><<<grid, 256, 0, stream>>>(
                      dst, input, scale, w, ws, routes, order, e, repeat, width,
                      cols);
                else
                  iluvatar_i8::GroupedProject<1><<<grid, 64, 0, stream>>>(
                      dst, input, scale, w, ws, routes, order, e, repeat, width,
                      cols);
                return;
              }
            }
#endif
            bool used_cuinfer = false;
#if defined(__IXCC__)
            if (compact_w8 && !fp16 && dst == gate &&
                compact_host_counts.size() == static_cast<size_t>(e)) {
                used_cuinfer = Blas<Device::Type::kIluvatar>::
                    TryCuinferW8A8GroupedGemm(
                        stream, cols, pairs, width, w, sa, ws, down, dst,
                        compact_host_counts, 0.0f, route_counts);
            }
            if (!used_cuinfer && compact_w8 && !fp16) {
              // Retain a complete fallback for deployments without the W8A8
              // grouped cuinfer entry point.
              iluvatar_i8::Quantize<false><<<m, 256, 0, stream>>>(
                  static_cast<const T*>(x.data()), qx, sx, h);
              iluvatar_i8::PackSortedInt8Rows<<<pairs, 256, 0, stream>>>(
                  qx, sx, sorted_pairs, reinterpret_cast<int8_t*>(down), sa,
                  pairs, k, h);
            }
#endif
            if (!used_cuinfer)
              iluvatar_i8::Project<<<pairs * ((cols + 63) / 64), dim3(64, 4),
                                     0, stream>>>(
                  dst, input, scale, w, ws, routes, e, repeat, width, cols,
                  m == 1);
          };
          project(gate, qx, sx, w13, s13, k, h, 2 * p);
          if constexpr (fp16) {
            moe_fused_dense_detail::SwigluKernel<dev, T>
                <<<1 + (pairs * p - 1) / 256, 256, 0, stream>>>(gate, act,
                                                                pairs, p);
            per_channel_i8_detail::
                Kernel<<<std::min(pairs, 65535), 256, 0, stream>>>(act, qa, sa,
                                                                   pairs, p);
          } else {
            iluvatar_i8::Quantize<true>
                <<<pairs, 256, 0, stream>>>(gate, qa, sa, p);
          }
#if defined(__IXCC__)
          if constexpr (!fp16) {
            if (compact_w8 &&
                compact_host_counts.size() == static_cast<size_t>(e) &&
                  Blas<Device::Type::kIluvatar>::TryCuinferW8A8GroupedGemm(
                      stream, h, pairs, p, w2.data(), sa, s2.data(), qa, down,
                      compact_host_counts, 0.0f, route_counts)) {
                if (h % 2 == 0)
                  iluvatar_i8::CombineSortedRoutesPacked<<<m, 256, 0, stream>>>(
                      static_cast<__nv_bfloat16*>(out.data()),
                      static_cast<const __nv_bfloat16*>(down), permutation,
                      static_cast<const float*>(weights.data()), m, k, h);
                else
                  iluvatar_i8::CombineSortedRoutes<<<m, 256, 0, stream>>>(
                      static_cast<__nv_bfloat16*>(out.data()),
                      static_cast<const __nv_bfloat16*>(down), permutation,
                      static_cast<const float*>(weights.data()), m, k, h);
                return;
              }
            if (h == 4096 && p == 96 && k == 8 && m <= 16) {
              if (m > 1) {
                iluvatar_i8::DownCombineBatch
                    <<<m * (h / 32), dim3(32, 8), 0, stream>>>(
                        static_cast<T*>(out.data()), qa, sa,
                        static_cast<const int8_t*>(w2.data()),
                        static_cast<const float*>(s2.data()), routes,
                        static_cast<const float*>(weights.data()), e, m);
                return;
              }
              iluvatar_i8::DownCombine<<<h / 32, dim3(32, 8), 0, stream>>>(
                  static_cast<T*>(out.data()), qa, sa,
                  static_cast<const int8_t*>(w2.data()),
                  static_cast<const float*>(s2.data()), routes,
                  static_cast<const float*>(weights.data()), e);
              return;
            }
          }
#endif
          project(down, qa, sa, w2, s2, 1, p, h);
          iluvatar_i8::Combine<<<m, 256, 0, stream>>>(
              static_cast<T*>(out.data()), down,
              static_cast<const float*>(weights.data()), k, h);
        },
        "Iluvatar::MoeW8A8");
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
