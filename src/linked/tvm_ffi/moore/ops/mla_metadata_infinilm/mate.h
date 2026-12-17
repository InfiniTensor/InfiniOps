#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_MLA_METADATA_INFINILM_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_MLA_METADATA_INFINILM_MATE_H_

#include <memory>
#include <mutex>

#include "base/mla_metadata_infinilm.h"

namespace infini::ops {
template <>
class Operator<MlaMetadataInfinilm, Device::Type::kMoore, 16>
    : public MlaMetadataInfinilm {
 public:
  bool capture_safe() const override { return true; }
  Operator(const Tensor lengths, const std::optional<Tensor> extra_lengths,
           const int64_t topk, const int64_t extra_topk, Tensor metadata,
           Tensor splits);
  ~Operator() override;
  void operator()(const Tensor lengths,
                  const std::optional<Tensor> extra_lengths, const int64_t topk,
                  const int64_t extra_topk, Tensor metadata,
                  Tensor splits) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
