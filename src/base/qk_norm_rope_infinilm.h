#ifndef INFINI_OPS_BASE_QK_NORM_ROPE_INFINILM_H_
#define INFINI_OPS_BASE_QK_NORM_ROPE_INFINILM_H_

#include "operator.h"

namespace infini::ops {

// DeepSeek V4 decode. The query uses BF16 self-normalization while the
// strided key uses a learned scale. Both rotate the last 64 channels.
class QkNormRopeInfinilm : public Operator<QkNormRopeInfinilm> {
 public:
  QkNormRopeInfinilm(const Tensor query, const Tensor key, const Tensor weight,
                     const Tensor positions, const Tensor cache, float eps,
                     Tensor query_out, Tensor key_out) {
    if (query.ndim() != 3 || query.size(2) != 512 || query.size(1) == 0 ||
        key.ndim() != 2 || key.size(1) != 512 || key.size(0) != query.size(0) ||
        key.stride(1) != 1 || key.stride(0) < 512 ||
        query_out.shape() != query.shape() || key_out.shape() != key.shape() ||
        weight.ndim() != 1 || weight.size(0) != 512 ||
        positions.numel() != query.size(0) ||
        positions.dtype() != DataType::kInt64 || cache.ndim() != 2 ||
        cache.size(1) != 64 || cache.dtype() != DataType::kFloat32)
      throw std::invalid_argument("invalid DeepSeek QK normalization layout");
    for (const auto t : {query, key, weight, query_out, key_out})
      if (t.dtype() != DataType::kBFloat16)
        throw std::invalid_argument("DeepSeek QK normalization requires BF16");
    for (const auto t : {query, weight, positions, cache, query_out, key_out})
      if (t.device() != key.device() || !t.IsContiguous())
        throw std::invalid_argument(
            "invalid DeepSeek QK normalization storage");
  }
  virtual void operator()(const Tensor query, const Tensor key,
                          const Tensor weight, const Tensor positions,
                          const Tensor cache, float eps, Tensor query_out,
                          Tensor key_out) const = 0;
};
}  // namespace infini::ops
#endif
