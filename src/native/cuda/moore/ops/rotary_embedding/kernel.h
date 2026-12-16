#ifndef INFINI_OPS_MOORE_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_MOORE_ROTARY_EMBEDDING_KERNEL_H_

#include <utility>

// clang-format off
#include <musa_runtime.h>
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/rotary_embedding/kernel.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kMoore>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaRotaryEmbedding<Runtime<Device::Type::kMoore>>::CudaRotaryEmbedding;

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key,
                  Tensor cos_sin_cache, int64_t head_size, bool is_neox,
                  int64_t rope_dim_offset, bool inverse) const override {
    using moore_rotary_embedding_detail::Pack;
    constexpr int kBlockSize = 512;
    constexpr ptrdiff_t kPackSize = sizeof(Pack) / sizeof(__mt_bfloat16);
    if (!num_tokens_ || !rot_dim_) return;
    const auto pairs = rot_dim_ / 2;
    if (!is_neox_ && query_type_ == DataType::kBFloat16 &&
        cos_sin_cache_type_ == DataType::kFloat32 && pairs <= 256) {
      const dim3 block(pairs, 256 / pairs);
      moore_rotary_embedding_detail::RotateInterleaved<<<
          num_tokens_, block, 0, static_cast<musaStream_t>(stream_)>>>(
          static_cast<const int64_t*>(positions.data()),
          static_cast<const float*>(cos_sin_cache.data()),
          cos_sin_cache_strides_[0], query_token_stride_, key_token_stride_,
          query_head_stride_, key_head_stride_, num_heads_,
          key ? num_kv_heads_ : 0, inverse_,
          static_cast<__mt_bfloat16*>(query.data()) + rope_dim_offset_,
          key ? static_cast<__mt_bfloat16*>(key->data()) + rope_dim_offset_
              : nullptr);
      return;
    }
    if (!key && num_heads_ && is_neox_ && query_type_ == DataType::kBFloat16 &&
        cos_sin_cache_type_ == DataType::kBFloat16 &&
        rot_dim_ >= 2 * kPackSize && rot_dim_ % (2 * kPackSize) == 0 &&
        rot_dim_ / (2 * kPackSize) <= kBlockSize &&
        query_token_stride_ % kPackSize == 0 &&
        query_head_stride_ % kPackSize == 0 &&
        rope_dim_offset_ % kPackSize == 0 &&
        cos_sin_cache_strides_[0] % kPackSize == 0 &&
        reinterpret_cast<uintptr_t>(query.data()) % alignof(Pack) == 0 &&
        reinterpret_cast<uintptr_t>(cos_sin_cache.data()) % alignof(Pack) ==
            0) {
      const auto packs = rot_dim_ / (2 * kPackSize);
      const dim3 block(packs, kBlockSize / packs);
      const dim3 grid(num_tokens_, (num_heads_ + block.y - 1) / block.y);
      auto* data = static_cast<__mt_bfloat16*>(query.data()) + rope_dim_offset_;
      moore_rotary_embedding_detail::
          RotatePacks<<<grid, block, 0, static_cast<musaStream_t>(stream_)>>>(
              reinterpret_cast<Pack*>(data),
              static_cast<const Pack*>(cos_sin_cache.data()),
              static_cast<const int64_t*>(positions.data()),
              query_token_stride_ / kPackSize, query_head_stride_ / kPackSize,
              cos_sin_cache_strides_[0] / kPackSize, num_heads_, inverse_);
      return;
    }
    CudaRotaryEmbedding::operator()(positions, query, key, cos_sin_cache,
                                    head_size, is_neox, rope_dim_offset,
                                    inverse);
  }
};

}  // namespace infini::ops

#endif
