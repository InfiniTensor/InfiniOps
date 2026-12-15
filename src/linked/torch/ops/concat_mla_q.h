#ifndef INFINI_OPS_LINKED_TORCH_OPS_CONCAT_MLA_Q_H_
#define INFINI_OPS_LINKED_TORCH_OPS_CONCAT_MLA_Q_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/concat_mla_q.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchConcatMlaQ : public ::infini::ops::ConcatMlaQ {
 public:
  using ::infini::ops::ConcatMlaQ::ConcatMlaQ;
  using ::infini::ops::ConcatMlaQ::operator();

  void operator()(const Tensor ql_nope, const Tensor q_pe,
                  Tensor q_out) const override {
    ValidateCallMetadata(ql_nope, q_pe, q_out);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_ql_nope = ToAten(ql_nope, ql_nope_metadata_);
    auto at_q_pe = ToAten(q_pe, q_pe_metadata_);
    auto at_q_out = ToAten(q_out, q_out_metadata_);
    Backend::Call(std::move(at_ql_nope), std::move(at_q_pe),
                  std::move(at_q_out));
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
