#ifndef INFINI_OPS_MARS_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_MARS_ROTARY_EMBEDDING_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops::mars_rope_detail {

template <typename T, int kElems>
__device__ __forceinline__ void LoadSmall(const T* __restrict__ p,
                                          T (&dst)[kElems]) {
  if constexpr (kElems == 4) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u) {
      const uint2 u = *reinterpret_cast<const uint2*>(p);
      std::memcpy(dst, &u, 8);
      return;
    }
  } else if constexpr (kElems == 2) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u) {
      const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(p);
      std::memcpy(dst, &u, 4);
      return;
    }
  }
#pragma unroll
  for (int e = 0; e < kElems; ++e) dst[e] = p[e];
}

template <typename T, int kElems>
__device__ __forceinline__ void StoreSmall(T* __restrict__ p,
                                           const T (&src)[kElems]) {
  if constexpr (kElems == 4) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u) {
      uint2 u;
      std::memcpy(&u, src, 8);
      *reinterpret_cast<uint2*>(p) = u;
      return;
    }
  } else if constexpr (kElems == 2) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u) {
      std::uint32_t u;
      std::memcpy(&u, src, 4);
      *reinterpret_cast<std::uint32_t*>(p) = u;
      return;
    }
  }
#pragma unroll
  for (int e = 0; e < kElems; ++e) p[e] = src[e];
}

// 1 wavefront (64 threads) per (head, token) for NeoX RoPE, ZERO integer
// division.
template <typename T, int kEmbedDim>
__global__ void Wave64NeoxRopeFixedKernel(
    const int64_t* __restrict__ positions, T* __restrict__ query,
    T* __restrict__ key, const T* __restrict__ cos_sin_cache,
    int64_t cache_token_stride, int64_t query_token_stride,
    int64_t key_token_stride, int64_t query_head_stride,
    int64_t key_head_stride, size_t num_heads, size_t rope_dim_offset,
    bool inverse) {
  constexpr int kElems = kEmbedDim / 64;
  const size_t h_lin = static_cast<size_t>(blockIdx.x);
  const size_t tok = static_cast<size_t>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int off = lane * kElems;

  const int64_t pos = positions[tok];
  const T* cache = cos_sin_cache + pos * cache_token_stride;
  T* data = (h_lin < num_heads)
                ? (query + tok * query_token_stride +
                   h_lin * query_head_stride + rope_dim_offset)
                : (key + tok * key_token_stride +
                   (h_lin - num_heads) * key_head_stride + rope_dim_offset);

  T c_raw[kElems], s_raw[kElems], x_raw[kElems], y_raw[kElems];
  LoadSmall<T, kElems>(cache + off, c_raw);
  LoadSmall<T, kElems>(cache + kEmbedDim + off, s_raw);
  LoadSmall<T, kElems>(data + off, x_raw);
  LoadSmall<T, kElems>(data + kEmbedDim + off, y_raw);

  T ox[kElems], oy[kElems];
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const float c = Caster<Device::Type::kMars>::template Cast<float>(c_raw[e]);
    float s = Caster<Device::Type::kMars>::template Cast<float>(s_raw[e]);
    if (inverse) s = -s;
    const float x = Caster<Device::Type::kMars>::template Cast<float>(x_raw[e]);
    const float y = Caster<Device::Type::kMars>::template Cast<float>(y_raw[e]);
    ox[e] = Caster<Device::Type::kMars>::template Cast<T>(fmaf(x, c, -y * s));
    oy[e] = Caster<Device::Type::kMars>::template Cast<T>(fmaf(y, c, x * s));
  }
  StoreSmall<T, kElems>(data + off, ox);
  StoreSmall<T, kElems>(data + kEmbedDim + off, oy);
}

template <typename T>
__global__ void Wave64NeoxRopeGenericKernel(
    const int64_t* __restrict__ positions, T* __restrict__ query,
    T* __restrict__ key, const T* __restrict__ cos_sin_cache,
    int64_t cache_token_stride, int64_t query_token_stride,
    int64_t key_token_stride, int64_t query_head_stride,
    int64_t key_head_stride, size_t num_heads, size_t embed_dim,
    size_t rope_dim_offset, bool inverse) {
  const size_t h_lin = static_cast<size_t>(blockIdx.x);
  const size_t tok = static_cast<size_t>(blockIdx.y);
  const int64_t pos = positions[tok];
  const T* cache = cos_sin_cache + pos * cache_token_stride;
  T* data = (h_lin < num_heads)
                ? (query + tok * query_token_stride +
                   h_lin * query_head_stride + rope_dim_offset)
                : (key + tok * key_token_stride +
                   (h_lin - num_heads) * key_head_stride + rope_dim_offset);
  for (size_t off = static_cast<size_t>(threadIdx.x); off < embed_dim;
       off += 64) {
    const float c =
        Caster<Device::Type::kMars>::template Cast<float>(cache[off]);
    float s = Caster<Device::Type::kMars>::template Cast<float>(
        cache[embed_dim + off]);
    if (inverse) s = -s;
    const float x =
        Caster<Device::Type::kMars>::template Cast<float>(data[off]);
    const float y = Caster<Device::Type::kMars>::template Cast<float>(
        data[embed_dim + off]);
    data[off] =
        Caster<Device::Type::kMars>::template Cast<T>(fmaf(x, c, -y * s));
    data[embed_dim + off] =
        Caster<Device::Type::kMars>::template Cast<T>(fmaf(y, c, x * s));
  }
}

}  // namespace infini::ops::mars_rope_detail

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMars>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaRotaryEmbedding<Runtime<Device::Type::kMars>>::CudaRotaryEmbedding;

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cos_sin_cache,
                  int64_t head_size, bool is_neox, int64_t rope_dim_offset,
                  bool inverse) const override {
    if (num_tokens_ == 0) return;
    if (is_neox_ && query_type_ == cos_sin_cache_type_ &&
        (query_type_ == DataType::kBFloat16 ||
         query_type_ == DataType::kFloat16)) {
      const size_t total_heads =
          num_heads_ + (key.has_value() ? num_kv_heads_ : 0);
      const size_t embed_dim = static_cast<size_t>(rot_dim_) / 2;
      auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
          stream_ ? stream_ : nullptr);
      dim3 grid(static_cast<unsigned>(total_heads),
                static_cast<unsigned>(num_tokens_));
      DispatchFunc<ReducedFloatTypes>(
          {static_cast<int64_t>(query_type_)},
          [&](auto list_tag) {
            using T = TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
            auto* q_ptr = reinterpret_cast<T*>(query.data());
            auto* k_ptr =
                key.has_value() ? reinterpret_cast<T*>(key->data()) : nullptr;
            const auto* cs_ptr =
                reinterpret_cast<const T*>(cos_sin_cache.data());
            const auto* pos_ptr =
                reinterpret_cast<const int64_t*>(positions.data());
            if (embed_dim == 64) {
              mars_rope_detail::Wave64NeoxRopeFixedKernel<T, 64>
                  <<<grid, 64, 0, stream>>>(
                      pos_ptr, q_ptr, k_ptr, cs_ptr, cos_sin_cache_strides_[0],
                      query_token_stride_, key_token_stride_,
                      query_head_stride_, key_head_stride_, num_heads_,
                      rope_dim_offset_, inverse_);
            } else if (embed_dim == 128) {
              mars_rope_detail::Wave64NeoxRopeFixedKernel<T, 128>
                  <<<grid, 64, 0, stream>>>(
                      pos_ptr, q_ptr, k_ptr, cs_ptr, cos_sin_cache_strides_[0],
                      query_token_stride_, key_token_stride_,
                      query_head_stride_, key_head_stride_, num_heads_,
                      rope_dim_offset_, inverse_);
            } else if (embed_dim == 256) {
              mars_rope_detail::Wave64NeoxRopeFixedKernel<T, 256>
                  <<<grid, 64, 0, stream>>>(
                      pos_ptr, q_ptr, k_ptr, cs_ptr, cos_sin_cache_strides_[0],
                      query_token_stride_, key_token_stride_,
                      query_head_stride_, key_head_stride_, num_heads_,
                      rope_dim_offset_, inverse_);
            } else {
              mars_rope_detail::Wave64NeoxRopeGenericKernel<T>
                  <<<grid, 64, 0, stream>>>(
                      pos_ptr, q_ptr, k_ptr, cs_ptr, cos_sin_cache_strides_[0],
                      query_token_stride_, key_token_stride_,
                      query_head_stride_, key_head_stride_, num_heads_,
                      embed_dim, rope_dim_offset_, inverse_);
            }
          },
          "MarsWave64RotaryEmbedding");
      return;
    }
    CudaRotaryEmbedding<Runtime<Device::Type::kMars>>::operator()(
        positions, query, key, cos_sin_cache, head_size, is_neox,
        rope_dim_offset, inverse);
  }
};

}  // namespace infini::ops

#endif
