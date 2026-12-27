#ifndef INFINI_OPS_ILUVATAR_FP8_SPARSE_MLA_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FP8_SPARSE_MLA_KERNEL_H_

#include "base/fp8_sparse_mla.h"

namespace infini::ops {

template <>
class Operator<Fp8SparseMla, Device::Type::kIluvatar, 0> : public Fp8SparseMla {
 public:
  using Fp8SparseMla::Fp8SparseMla;
  using Fp8SparseMla::operator();
  bool capture_safe() const override {
    return workspace_ != nullptr &&
           workspace_size_in_bytes_ >= workspace_size_in_bytes();
  }

  std::size_t workspace_size_in_bytes() const override;

  void operator()(const Tensor query, const Tensor kv_cache,
                  const Tensor indices, const Tensor topk_lens,
                  const double scale, Tensor output) const override;
};

}  // namespace infini::ops

#endif
