#ifndef INFINI_OPS_MOORE_QK_NORM_ROPE_STORE_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_QK_NORM_ROPE_STORE_INFINILM_KERNEL_H_
#include "base/qk_norm_rope_store_infinilm.h"
#include "native/cuda/moore/qk_norm_rope.cuh"
namespace infini::ops {
template <>
class Operator<QkNormRopeStoreInfinilm, Device::Type::kMoore>
    : public QkNormRopeStoreInfinilm {
 public:
  using QkNormRopeStoreInfinilm::QkNormRopeStoreInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor query, const Tensor key, const Tensor weight,
                  const Tensor positions, const Tensor cache,
                  const Tensor starts, const Tensor slots, float eps,
                  Tensor query_out, Tensor raw) const override {
    if (!query.numel()) return;
    using B = __mt_bfloat16;
    moore_qk_norm_rope_detail::fused<true>
        <<<query.size(0) * (query.size(1) + 1), 512, 0,
           static_cast<musaStream_t>(stream_)>>>(
            static_cast<const B*>(query.data()),
            static_cast<const B*>(key.data()),
            static_cast<const B*>(weight.data()),
            static_cast<const int64_t*>(positions.data()),
            static_cast<const float*>(cache.data()),
            static_cast<B*>(query_out.data()), nullptr, query.size(1),
            key.stride(0), eps, static_cast<const int32_t*>(starts.data()),
            static_cast<const int32_t*>(slots.data()),
            query.size(0) / slots.size(0), static_cast<uint8_t*>(raw.data()),
            raw.size(0), raw.stride(0));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore QK cache store failed");
  }
};
}  // namespace infini::ops
#endif
