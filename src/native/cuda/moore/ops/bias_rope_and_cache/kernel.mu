#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cassert>
#include <cstdint>

#include "native/cuda/moore/ops/bias_rope_and_cache/kernel.h"

namespace infini::ops {
namespace {

constexpr int kHeadSize = 128;
constexpr int kPackSize = 8;
constexpr int kHeadPacks = kHeadSize / kPackSize;
constexpr int kHeadsPerBlock = 4;

struct alignas(16) Pack {
  __mt_bfloat16 values[kPackSize];
};

struct Layout {
  int64_t row;
  int64_t token;
  int64_t head;
};

__device__ __forceinline__ Pack AddBias(const float* input, Pack bias) {
  const auto* vectors = reinterpret_cast<const float4*>(input);
  Pack out;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto value = vectors[i];
    const float values[] = {value.x, value.y, value.z, value.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int lane = i * 4 + j;
      out.values[lane] = __float2bfloat16_rn(
          __fadd_rn(values[j], __bfloat162float(bias.values[lane])));
    }
  }
  return out;
}

__global__ void BiasRotateAppend(const float* qkv, const Pack* bias,
                                 Pack* query, Pack* key_cache,
                                 Pack* value_cache, const Pack* table,
                                 const int64_t* positions, const int32_t* past,
                                 const int32_t* rows, Layout key_layout,
                                 Layout value_layout, Layout query_layout,
                                 int heads, int capacity, int physical_rows) {
  const int batch = blockIdx.x;
  const int index = blockIdx.y * kHeadsPerBlock + threadIdx.y;
  const int pack = threadIdx.x;
  const int position = past[batch];
  const int row = rows[batch];
  if (index >= 2 * heads || row < 0 || row >= physical_rows || position < 0 ||
      position >= capacity) {
    return;
  }

  const bool is_query = index < heads;
  const int head = is_query ? index : index - heads;
  const auto* input =
      qkv + (batch * 3 * heads + index) * kHeadSize + pack * kPackSize;
  const auto* bias_head = bias + index * kHeadPacks + pack;
  auto* output =
      is_query ? query + batch * query_layout.row + head * query_layout.head
               : key_cache + row * key_layout.row +
                     position * key_layout.token + head * key_layout.head;
  const auto* coefficients = table + positions[batch] * kHeadPacks + pack;
  auto lo = AddBias(input, bias_head[0]);
  auto hi = AddBias(input + kHeadSize / 2, bias_head[kHeadPacks / 2]);
  const auto cosine = coefficients[0];
  const auto sine = coefficients[kHeadPacks / 2];
#pragma unroll
  for (int i = 0; i < kPackSize; ++i) {
    const float x = __bfloat162float(lo.values[i]);
    const float y = __bfloat162float(hi.values[i]);
    const float cs = __bfloat162float(cosine.values[i]);
    const float sn = __bfloat162float(sine.values[i]);
    lo.values[i] = __float2bfloat16_rn(x * cs - y * sn);
    hi.values[i] = __float2bfloat16_rn(y * cs + x * sn);
  }
  output[pack] = lo;
  output[pack + kHeadPacks / 2] = hi;

  if (!is_query) {
    const auto* value = input + heads * kHeadSize;
    const auto* value_bias = bias_head + heads * kHeadPacks;
    auto* dst = value_cache + row * value_layout.row +
                position * value_layout.token + head * value_layout.head + pack;
    dst[0] = AddBias(value, value_bias[0]);
    dst[kHeadPacks / 2] =
        AddBias(value + kHeadSize / 2, value_bias[kHeadPacks / 2]);
  }
}

}  // namespace

bool Operator<internal::BiasRopeAndCache, Device::Type::kMoore>::supports(
    const Tensor accumulation, const Tensor bias, const Tensor cosine,
    const Tensor sine, const Tensor positions, const Tensor past_lengths,
    const Tensor cache_rows, Tensor query, Tensor key_cache,
    Tensor value_cache) {
  if (query.ndim() != 4 || key_cache.ndim() != 4 ||
      key_cache.shape() != value_cache.shape() || query.size(1) != 1 ||
      query.size(0) == 0 || query.size(2) == 0 || key_cache.size(0) == 0 ||
      key_cache.size(1) == 0 || accumulation.ndim() != 2 ||
      !accumulation.IsContiguous() ||
      accumulation.dtype() != rt::DataType::kFloat32 ||
      accumulation.size(0) != query.size(0) ||
      accumulation.size(1) != 3 * query.size(2) * kHeadSize ||
      reinterpret_cast<uintptr_t>(accumulation.data()) % alignof(Pack) != 0 ||
      cosine.ndim() != 2 || cosine.size(0) == 0 ||
      cosine.size(1) != kHeadSize / 2 || sine.shape() != cosine.shape() ||
      cosine.dtype() != rt::DataType::kBFloat16 ||
      sine.dtype() != cosine.dtype() || sine.strides() != cosine.strides() ||
      cosine.stride(0) != kHeadSize || cosine.stride(1) != 1 ||
      bias.ndim() != 1 || bias.dtype() != rt::DataType::kBFloat16 ||
      bias.stride(0) != 1 || bias.size(0) != 3 * query.size(2) * kHeadSize ||
      reinterpret_cast<uintptr_t>(bias.data()) % alignof(Pack) != 0 ||
      reinterpret_cast<uintptr_t>(cosine.data()) % alignof(Pack) != 0 ||
      reinterpret_cast<uintptr_t>(sine.data()) !=
          reinterpret_cast<uintptr_t>(cosine.data()) +
              kHeadSize / 2 * sizeof(__mt_bfloat16)) {
    return false;
  }
  for (const auto& tensor :
       {accumulation, bias, cosine, sine, positions, past_lengths, cache_rows,
        key_cache, value_cache}) {
    if (tensor.device() != query.device()) return false;
  }
  if (positions.dtype() != rt::DataType::kInt64 ||
      past_lengths.dtype() != rt::DataType::kInt32 ||
      cache_rows.dtype() != rt::DataType::kInt32) {
    return false;
  }
  for (const auto& tensor : {positions, past_lengths, cache_rows}) {
    if (tensor.numel() != query.size(0) || !tensor.IsContiguous()) return false;
  }
  for (const auto& tensor : {query, key_cache, value_cache}) {
    if (tensor.dtype() != rt::DataType::kBFloat16 ||
        tensor.size(3) != kHeadSize || tensor.size(2) != query.size(2) ||
        tensor.stride(3) != 1 ||
        reinterpret_cast<uintptr_t>(tensor.data()) % alignof(Pack) != 0 ||
        tensor.stride(0) % kPackSize != 0 ||
        tensor.stride(1) % kPackSize != 0 ||
        tensor.stride(2) % kPackSize != 0) {
      return false;
    }
  }
  return true;
}

void Operator<internal::BiasRopeAndCache, Device::Type::kMoore>::operator()(
    const Tensor accumulation, const Tensor bias, const Tensor cosine,
    const Tensor /*sine*/, const Tensor positions, const Tensor past_lengths,
    const Tensor cache_rows, Tensor query, Tensor key_cache,
    Tensor value_cache) const {
  const auto layout = [](const Tensor& tensor) {
    return Layout{tensor.stride(0) / kPackSize, tensor.stride(1) / kPackSize,
                  tensor.stride(2) / kPackSize};
  };
  const int heads = query.size(2);
  const dim3 grid(query.size(0),
                  (2 * heads + kHeadsPerBlock - 1) / kHeadsPerBlock);
  const dim3 block(kHeadPacks / 2, kHeadsPerBlock);
  BiasRotateAppend<<<grid, block, 0, static_cast<musaStream_t>(stream_)>>>(
      static_cast<const float*>(accumulation.data()),
      static_cast<const Pack*>(bias.data()), static_cast<Pack*>(query.data()),
      static_cast<Pack*>(key_cache.data()),
      static_cast<Pack*>(value_cache.data()),
      static_cast<const Pack*>(cosine.data()),
      static_cast<const int64_t*>(positions.data()),
      static_cast<const int32_t*>(past_lengths.data()),
      static_cast<const int32_t*>(cache_rows.data()), layout(key_cache),
      layout(value_cache), layout(query), heads, key_cache.size(1),
      key_cache.size(0));
  assert(musaGetLastError() == musaSuccess);
}

}  // namespace infini::ops
