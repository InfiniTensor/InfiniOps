#ifndef INFINI_OPS_LINKED_TORCH_OPS_MOE_ARGSORT_BINCOUNT_H_
#define INFINI_OPS_LINKED_TORCH_OPS_MOE_ARGSORT_BINCOUNT_H_

#include <cstdint>
#include <utility>

#include "base/moe_argsort_bincount.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchMoeArgsortBincount : public ::infini::ops::MoeArgsortBincount {
 public:
  using ::infini::ops::MoeArgsortBincount::MoeArgsortBincount;
  using ::infini::ops::MoeArgsortBincount::operator();

  void operator()(const Tensor topk_ids, const int64_t num_experts,
                  Tensor tokens_per_experts, Tensor sorted_indices,
                  Tensor inv_pos) const override {
    ValidateCallMetadata(topk_ids, num_experts, tokens_per_experts,
                         sorted_indices, inv_pos);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(topk_ids, topk_ids_metadata_),
                  ToAten(tokens_per_experts, tokens_per_experts_metadata_),
                  ToAten(sorted_indices, sorted_indices_metadata_),
                  ToAten(inv_pos, inv_pos_metadata_), num_experts);
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    return ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
        metadata.dtype(), device_index_);
  }
};

}  // namespace infini::ops::linked::torch

#endif
