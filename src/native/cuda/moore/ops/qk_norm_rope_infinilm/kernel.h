#ifndef INFINI_OPS_MOORE_QK_NORM_ROPE_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_QK_NORM_ROPE_INFINILM_KERNEL_H_

#include "base/qk_norm_rope_infinilm.h"
#include "native/cuda/moore/qk_norm_rope.cuh"
namespace infini::ops {
template <>
class Operator<QkNormRopeInfinilm, Device::Type::kMoore>
    : public QkNormRopeInfinilm {
 public:
  using QkNormRopeInfinilm::QkNormRopeInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor query, const Tensor key, const Tensor weight,
                  const Tensor positions, const Tensor cache, float eps,
                  Tensor query_out, Tensor key_out) const override {
    if (!query.numel()) return;
    using B = __mt_bfloat16;
    moore_qk_norm_rope_detail::fused<false>
        <<<query.size(0) * (query.size(1) + 1), 512, 0,
           static_cast<musaStream_t>(stream_)>>>(
            static_cast<const B*>(query.data()),
            static_cast<const B*>(key.data()),
            static_cast<const B*>(weight.data()),
            static_cast<const int64_t*>(positions.data()),
            static_cast<const float*>(cache.data()),
            static_cast<B*>(query_out.data()), static_cast<B*>(key_out.data()),
            query.size(1), key.stride(0), eps);
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore QK normalization launch failed");
  }
};
}  // namespace infini::ops
#endif
