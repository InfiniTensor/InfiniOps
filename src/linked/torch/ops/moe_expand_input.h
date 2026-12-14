#ifndef INFINI_OPS_LINKED_TORCH_OPS_MOE_EXPAND_INPUT_H_
#define INFINI_OPS_LINKED_TORCH_OPS_MOE_EXPAND_INPUT_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "base/moe_expand_input.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchMoeExpandInput : public ::infini::ops::MoeExpandInput {
 public:
  using ::infini::ops::MoeExpandInput::MoeExpandInput;
  using ::infini::ops::MoeExpandInput::operator();

  void operator()(const Tensor hidden_states, const Tensor inv_pos,
                  const int64_t top_k, const int64_t group_size,
                  const int64_t format, Tensor expand_states,
                  std::optional<Tensor> expand_scales) const override {
    ValidateCallMetadata(hidden_states, inv_pos, expand_states, expand_scales);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(expand_states, expand_states_metadata_),
                  ToOptionalAten(expand_scales, expand_scales_metadata_),
                  ToAten(hidden_states, hidden_states_metadata_),
                  ToAten(inv_pos, inv_pos_metadata_), top_k, group_size,
                  format);
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    return ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
        metadata.dtype(), device_index_);
  }

  std::optional<at::Tensor> ToOptionalAten(
      const std::optional<Tensor>& tensor,
      const std::optional<Tensor>& metadata) const {
    if (!tensor) return std::nullopt;
    return ToAten(*tensor, *metadata);
  }
};

}  // namespace infini::ops::linked::torch

#endif
