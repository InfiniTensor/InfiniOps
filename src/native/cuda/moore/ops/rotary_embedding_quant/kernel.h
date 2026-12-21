#ifndef INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_H_
#define INFINI_OPS_MOORE_ROTARY_EMBEDDING_QUANT_KERNEL_H_

#include "base/rotary_embedding_quant.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<RotaryEmbeddingQuant, Device::Type::kMoore>
    : public RotaryEmbeddingQuant {
 public:
  bool capture_safe() const override { return true; }

  using RotaryEmbeddingQuant::RotaryEmbeddingQuant;

  void operator()(const Tensor positions, const Tensor input,
                  const Tensor cos_sin_cache, const int64_t rope_dim_offset,
                  const bool is_neox, const bool inverse,
                  const int64_t group_size, Tensor out,
                  Tensor scale) const override {
    if (!input.size(0)) return;
    const auto tokens = input.size(0), heads = input.size(1),
               dim = input.size(2);
    if (heads == 8 && dim == 512 && group_size == 128 && out.size(0) == 1 &&
        cos_sin_cache.size(1) == 64 && rope_dim_offset == 448 && !is_neox &&
        inverse && tokens <= 80) {
      moore_rotary_quant_detail::RotateDecode<<<
          tokens * 8, 128, 0, static_cast<musaStream_t>(stream_)>>>(
          static_cast<const int64_t*>(positions.data()),
          static_cast<const __mt_bfloat16*>(input.data()),
          static_cast<const float*>(cos_sin_cache.data()),
          static_cast<uint8_t*>(out.data()), static_cast<float*>(scale.data()));
      [[maybe_unused]] const auto status = musaGetLastError();
      assert(status == musaSuccess);
      return;
    }
    DispatchFunc<List<64, 128>>(
        group_size,
        [&](auto tag) {
          moore_rotary_quant_detail::RotaryQuant<decltype(tag)::value>
              <<<dim3(tokens, heads, (dim / group_size + 3) / 4), 128, 0,
                 static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const int64_t*>(positions.data()),
                  static_cast<const __mt_bfloat16*>(input.data()),
                  static_cast<const float*>(cos_sin_cache.data()),
                  static_cast<uint8_t*>(out.data()),
                  static_cast<float*>(scale.data()), tokens, heads, dim,
                  heads / out.size(0), cos_sin_cache.size(1), rope_dim_offset,
                  is_neox, inverse);
        },
        "Moore RotaryEmbeddingQuant");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops
#endif
