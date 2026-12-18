#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "base/query_norm_rope_infinilm.h"
#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_utils.h"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"

namespace infini::ops {
namespace v4_query_norm_rope_detail {

template <typename Position, unsigned Block>
static __global__ void Normalize(const __nv_bfloat16* input,
                                 const float* weight, const Position* positions,
                                 const float* frequencies, float epsilon,
                                 size_t heads, size_t frequency_rows,
                                 __nv_bfloat16* output) {
  const auto head = blockIdx.x;
  const auto* query = input + size_t(head) * 512;
  auto* result = output + size_t(head) * 512;
  const auto position = positions[head / heads];
  const auto* frequency = position >= 0 && size_t(position) < frequency_rows
                              ? frequencies + size_t(position) * 64
                              : nullptr;
  const auto lane = threadIdx.x;
  // Use the same block reduction as FP32 RMSNorm, then round to BF16
  // before applying the interleaved rotary embedding.
  constexpr auto dev = Device::Type::kIluvatar;
  const float ss = SumSquared<Block, dev, __nv_bfloat16, float>(query, 512);
  __shared__ float inverse;
  if (!lane) inverse = rsqrtf(ss / 512.f + epsilon);
  __syncthreads();
  for (unsigned pair = lane; pair < 256; pair += Block) {
    const unsigned i = 2 * pair;
    __nv_bfloat16 x =
        __float2bfloat16(__bfloat162float(query[i]) * weight[i] * inverse);
    __nv_bfloat16 y = __float2bfloat16(__bfloat162float(query[i + 1]) *
                                       weight[i + 1] * inverse);
    if (frequency && pair >= 224) {
      const float cosine = frequency[pair - 224], sine = frequency[pair - 192];
      const float u = __bfloat162float(x), v = __bfloat162float(y);
      x = __float2bfloat16(u * cosine - v * sine);
      // Match the standalone rotation's contraction, including the
      // intermediate rounding of the cosine product.
      y = __float2bfloat16(__fmaf_rn(u, sine, __fmul_rn(v, cosine)));
    }
    result[i] = x;
    result[i + 1] = y;
  }
}

// The CoreX block reduction sums adjacent pairs within each 64-lane warp
// and then adds warp totals in order. Reproduce that tree with eight
// adjacent values per lane, without the idle warps of a device-sized block.
struct alignas(16) QueryPack {
  __nv_bfloat16 x[8];
};

template <typename Position>
static __global__ void NormalizeWarp(const QueryPack* input,
                                     const float4* weight,
                                     const Position* positions,
                                     const float* frequencies, float epsilon,
                                     size_t heads, size_t frequency_rows,
                                     QueryPack* output) {
  const unsigned lane = threadIdx.x;
  const size_t offset = size_t(blockIdx.x) * 64 + lane;
  const QueryPack q = input[offset];
  const float4 w0 = weight[2 * lane], w1 = weight[2 * lane + 1];
  const float w[] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float v[8], squares[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __bfloat162float(q.x[i]);
    squares[i] = __fmul_rn(v[i], v[i]);
  }
#pragma unroll
  for (int stride = 1; stride < 8; stride *= 2) {
#pragma unroll
    for (int i = 0; i < 8; i += 2 * stride) squares[i] += squares[i + stride];
  }
  constexpr unsigned mask = ~0u;
  float sum = squares[0];
#pragma unroll
  for (int bit = 1; bit < 8; bit *= 2)
    sum += __shfl_xor_sync(mask, sum, bit, 64);
  float ss = __shfl_sync(mask, sum, 0, 64);
#pragma unroll
  for (int i = 8; i < 64; i += 8) ss += __shfl_sync(mask, sum, i, 64);
  const float inverse = rsqrtf(ss / 512.f + epsilon);
  QueryPack result;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    result.x[i] = __float2bfloat16(v[i] * w[i] * inverse);
  if (lane >= 56) {
    const auto position = positions[blockIdx.x / heads];
    if (position >= 0 && size_t(position) < frequency_rows) {
      const auto* fr = frequencies + size_t(position) * 64 + (lane - 56) * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float u = __bfloat162float(result.x[2 * i]);
        const float t = __bfloat162float(result.x[2 * i + 1]);
        result.x[2 * i] = __float2bfloat16(u * fr[i] - t * fr[i + 32]);
        result.x[2 * i + 1] =
            __float2bfloat16(__fmaf_rn(u, fr[i + 32], __fmul_rn(t, fr[i])));
      }
    }
  }
  output[offset] = result;
}

// The index key starts in FP32 and only rounds to BF16 after RoPE.
template <typename Position, unsigned BlockSize>
static __global__ void NormalizeIndexKey(const float* input,
                                         const float* weight,
                                         const Position* positions,
                                         const float* frequencies,
                                         float epsilon, size_t frequency_rows,
                                         __nv_bfloat16* output) {
  constexpr auto kDevice = Device::Type::kIluvatar;
  using Convert = Caster<kDevice>;
  constexpr size_t kWidth = 128;
  constexpr unsigned kRopePairs = 32;
  const auto* row = input + size_t(blockIdx.x) * kWidth;
  auto* result = output + size_t(blockIdx.x) * kWidth;
  // Keep the generic FP32 RmsNorm's block size, reduction and multiply order.
  const float squared_sum =
      SumSquared<BlockSize, kDevice, float, float>(row, kWidth);
  __shared__ float inverse;
  if (threadIdx.x == 0) {
    inverse = rsqrtf(squared_sum / static_cast<float>(kWidth) + epsilon);
  }
  __syncthreads();
  const unsigned pair = threadIdx.x;
  if (pair >= kWidth / 2) return;
  const unsigned lo = 2 * pair;
  const unsigned hi = lo + 1;
  float values[2]{__fmul_rn(__fmul_rn(row[lo], weight[lo]), inverse),
                  __fmul_rn(__fmul_rn(row[hi], weight[hi]), inverse)};
  const auto position = positions[blockIdx.x];
  if (pair >= kWidth / 2 - kRopePairs && position >= 0 &&
      size_t(position) < frequency_rows) {
    const auto* frequency = frequencies + size_t(position) * (2 * kRopePairs) +
                            pair - (kWidth / 2 - kRopePairs);
    // Preserve the standalone FP32 rotation's rounded y products before
    // contraction. A different contraction changes BF16 ties near zero.
    const float x = values[0], y = values[1];
    const float c = frequency[0], s = frequency[kRopePairs];
    values[0] = __fmaf_rn(x, c, -__fmul_rn(y, s));
    values[1] = __fmaf_rn(x, s, __fmul_rn(y, c));
  }
  result[lo] = Convert::template Cast<__nv_bfloat16>(values[0]);
  result[hi] = Convert::template Cast<__nv_bfloat16>(values[1]);
}

}  // namespace v4_query_norm_rope_detail

template <>
class Operator<QueryNormRopeInfinilm, Device::Type::kIluvatar>
    : public QueryNormRopeInfinilm {
 public:
  static bool supports(const Tensor query, const Tensor weight,
                       const Tensor positions, const Tensor frequencies,
                       float epsilon, const Tensor output) {
    const auto max_grid =
        static_cast<size_t>(std::numeric_limits<int32_t>::max());
    const bool query_heads = query.ndim() == 3 && query.size(0) &&
                             query.size(1) && query.size(2) == 512 &&
                             query.numel() / 512 <= max_grid &&
                             query.dtype() == DataType::kBFloat16;
    const bool index_key = query.ndim() == 2 && query.size(0) &&
                           query.size(0) <= max_grid && query.size(1) == 128 &&
                           query.dtype() == DataType::kFloat32;
    return query.device().type() == Device::Type::kIluvatar &&
           (query_heads || index_key) && query.IsContiguous() &&
           weight.device() == query.device() &&
           weight.dtype() == DataType::kFloat32 &&
           weight.shape() == Tensor::Shape{query.size(-1)} &&
           weight.IsContiguous() && positions.device() == query.device() &&
           positions.IsContiguous() &&
           (positions.dtype() == DataType::kInt32 ||
            positions.dtype() == DataType::kInt64) &&
           positions.shape() == Tensor::Shape{query.size(0)} &&
           frequencies.device() == query.device() &&
           frequencies.dtype() == DataType::kFloat32 &&
           frequencies.ndim() == 2 && frequencies.size(0) &&
           frequencies.size(1) == 64 && frequencies.IsContiguous() &&
           std::isfinite(epsilon) && epsilon > 0 &&
           output.device() == query.device() &&
           output.dtype() == DataType::kBFloat16 &&
           output.shape() == query.shape() && output.IsContiguous();
  }

  Operator(const Tensor query, const Tensor weight, const Tensor positions,
           const Tensor frequencies, float epsilon, Tensor output)
      : QueryNormRopeInfinilm(query, weight, positions, frequencies, epsilon,
                                output) {
    if (!supports(query, weight, positions, frequencies, epsilon, output))
      throw std::invalid_argument("Unsupported DeepSeek V4 fused query inputs");
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor query, const Tensor weight,
                  const Tensor positions, const Tensor frequencies,
                  float epsilon, Tensor output) const override {
    if (!supports(query, weight, positions, frequencies, epsilon, output))
      throw std::invalid_argument("DeepSeek V4 fused query inputs changed");
    const auto stream = static_cast<cudaStream_t>(stream_);
    if (query.ndim() == 2) {
      const auto blocks = static_cast<unsigned>(query.size(0));
      const auto block_size =
          RuntimeUtils<Device::Type::kIluvatar>::GetOptimalBlockSize();
      const auto launch_index_key = [&](auto position, auto block) {
        using Position = decltype(position);
        constexpr unsigned kBlockSize = decltype(block)::value;
        v4_query_norm_rope_detail::NormalizeIndexKey<Position, kBlockSize>
            <<<blocks, kBlockSize, 0, stream>>>(
                static_cast<const float*>(query.data()),
                static_cast<const float*>(weight.data()),
                static_cast<const Position*>(positions.data()),
                static_cast<const float*>(frequencies.data()), epsilon,
                frequencies.size(0),
                static_cast<__nv_bfloat16*>(output.data()));
      };
      const auto dispatch_index_key = [&](auto position) {
        if (block_size == 256)
          launch_index_key(position, std::integral_constant<unsigned, 256>{});
        else
          launch_index_key(position, std::integral_constant<unsigned, 128>{});
      };
      if (positions.dtype() == DataType::kInt32)
        dispatch_index_key(int32_t{});
      else
        dispatch_index_key(int64_t{});
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("DeepSeek V4 fused index key launch failed");
      return;
    }
    const auto blocks = static_cast<unsigned>(query.numel() / 512);
    const int threads =
        RuntimeUtils<Device::Type::kIluvatar>::GetOptimalBlockSize();
    const bool vectorized =
        threads >= 512 && CUB_PTX_WARP_THREADS == 64 &&
        DevicePropertyCache::GetCurrentDeviceProps().warpSize == 64 &&
        (reinterpret_cast<uintptr_t>(query.data()) %
         alignof(v4_query_norm_rope_detail::QueryPack)) == 0 &&
        (reinterpret_cast<uintptr_t>(output.data()) %
         alignof(v4_query_norm_rope_detail::QueryPack)) == 0 &&
        (reinterpret_cast<uintptr_t>(weight.data()) % alignof(float4)) == 0;
    const auto dispatch = [&](auto position) {
      if (vectorized) {
        using namespace v4_query_norm_rope_detail;
        using Position = decltype(position);
        NormalizeWarp<Position><<<blocks, 64, 0, stream>>>(
            static_cast<const QueryPack*>(query.data()),
            static_cast<const float4*>(weight.data()),
            static_cast<const Position*>(positions.data()),
            static_cast<const float*>(frequencies.data()), epsilon,
            query.size(1), frequencies.size(0),
            static_cast<QueryPack*>(output.data()));
        return;
      }
      DispatchFunc<AllCudaBlockSizes>(
          {threads},
          [&](auto tag) {
            constexpr unsigned block = ListGet<0>(tag);
            using Position = decltype(position);
            v4_query_norm_rope_detail::Normalize<Position, block>
                <<<blocks, block, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(query.data()),
                    static_cast<const float*>(weight.data()),
                    static_cast<const Position*>(positions.data()),
                    static_cast<const float*>(frequencies.data()), epsilon,
                    query.size(1), frequencies.size(0),
                    static_cast<__nv_bfloat16*>(output.data()));
          },
          "Iluvatar query norm and RoPE");
    };
    if (positions.dtype() == DataType::kInt32)
      dispatch(int32_t{});
    else
      dispatch(int64_t{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 fused query launch failed");
  }
};

}  // namespace infini::ops
