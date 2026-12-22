#ifndef INFINI_OPS_HYGON_ROTARY_EMBEDDING_KERNEL_H_
#define INFINI_OPS_HYGON_ROTARY_EMBEDDING_KERNEL_H_

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/ops/rotary_embedding/rope_heads.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kHygon>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kHygon>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaRotaryEmbedding<Runtime<Device::Type::kHygon>>::CudaRotaryEmbedding;

  void operator()(const Tensor positions, Tensor query,
                  std::optional<Tensor> key, const Tensor cache,
                  int64_t head_size, bool neox, int64_t offset,
                  bool inverse) const override {
    const size_t kheads = key ? num_kv_heads_ : 0;
    // A head CTA may write concurrently only when tensor rows and Q/K ranges
    // are nonoverlapping. Preserve the generic sequential path for aliases.
    bool independent =
        num_heads_ > 0 && query_head_stride_ >= 128 &&
        query_token_stride_ >= (num_heads_ - 1) * query_head_stride_ + 128;
    if (key && independent) {
      independent = kheads > 0 && key_head_stride_ >= 128 &&
                    key_token_stride_ >= (kheads - 1) * key_head_stride_ + 128;
      if (independent) {
        const uintptr_t qb = reinterpret_cast<uintptr_t>(query.data());
        const uintptr_t kb = reinterpret_cast<uintptr_t>(key->data());
        const uintptr_t qr =
            qb + 2 * ((num_heads_ - 1) * query_head_stride_ + 128);
        const uintptr_t kr = kb + 2 * ((kheads - 1) * key_head_stride_ + 128);
        const uintptr_t qe = qr + 2 * (num_tokens_ - 1) * query_token_stride_;
        const uintptr_t ke = kr + 2 * (num_tokens_ - 1) * key_token_stride_;
        bool separate = qe <= kb || ke <= qb;
        if (!separate && query_token_stride_ == key_token_stride_ &&
            (qr <= kb || kr <= qb))
          separate = (qr > kr ? qr : kr) - (qb < kb ? qb : kb) <=
                     2 * query_token_stride_;
        independent = separate;
      }
    }
    if (independent && rot_dim_ == 128 && head_size_ == 128 &&
        rope_dim_offset_ == 0 && !inverse_ && is_neox_ && num_tokens_ > 0 &&
        num_tokens_ <= 16 && num_heads_ + kheads <= 65535 &&
        query_type_ == cos_sin_cache_type_ &&
        (query_type_ == DataType::kFloat16 ||
         query_type_ == DataType::kBFloat16)) {
      auto launch = [&](auto* type) {
        using T = std::remove_pointer_t<decltype(type)>;
        hygon_rope_heads::RotateHeads128<T, T, true>
            <<<dim3(num_tokens_, num_heads_ + kheads), 64, 0,
               static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const int64_t*>(positions.data()),
                static_cast<T*>(query.data()),
                key ? static_cast<T*>(key->data()) : nullptr,
                static_cast<const T*>(cache.data()), cos_sin_cache_strides_[0],
                query_token_stride_, key_token_stride_, query_head_stride_,
                key_head_stride_, num_heads_, kheads);
      };
      if (query_type_ == DataType::kFloat16)
        launch(static_cast<half*>(nullptr));
      else
        launch(static_cast<__nv_bfloat16*>(nullptr));
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Hygon head parallel RoPE launch failed");
      return;
    }
    CudaRotaryEmbedding<Runtime<Device::Type::kHygon>>::operator()(
        positions, query, key, cache, head_size, neox, offset, inverse);
  }
};

}  // namespace infini::ops

#endif
