#ifndef INFINI_OPS_LINKED_TORCH_OPS_MAP_PREFILL_REQUEST_BLOCK_INDICES_H_
#define INFINI_OPS_LINKED_TORCH_OPS_MAP_PREFILL_REQUEST_BLOCK_INDICES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/map_prefill_request_block_indices.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchMapPrefillRequestBlockIndices
    : public ::infini::ops::MapPrefillRequestBlockIndices {
 public:
  using ::infini::ops::MapPrefillRequestBlockIndices::
      MapPrefillRequestBlockIndices;
  using ::infini::ops::MapPrefillRequestBlockIndices::operator();

  void operator()(const Tensor req_id, const Tensor block_table,
                  const Tensor token_indices, const int64_t block_size,
                  const bool has_prefill_workspace,
                  std::optional<Tensor> prefill_workspace_request_ids,
                  std::optional<Tensor> prefill_workspace_starts,
                  Tensor output) const override {
    ValidateCallMetadata(req_id, block_table, token_indices, block_size,
                         has_prefill_workspace, prefill_workspace_request_ids,
                         prefill_workspace_starts, output);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_req_id = ToAten(req_id, req_id_metadata_);
    auto at_block_table = ToAten(block_table, block_table_metadata_);
    auto at_token_indices = ToAten(token_indices, token_indices_metadata_);
    auto at_prefill_workspace_request_ids = ToOptionalAten(
        prefill_workspace_request_ids, prefill_workspace_request_ids_metadata_);
    auto at_prefill_workspace_starts = ToOptionalAten(
        prefill_workspace_starts, prefill_workspace_starts_metadata_);
    auto at_output = ToAten(output, output_metadata_);
    Backend::Call(std::move(at_req_id), std::move(at_block_table),
                  std::move(at_token_indices), block_size,
                  has_prefill_workspace,
                  std::move(at_prefill_workspace_request_ids),
                  std::move(at_prefill_workspace_starts), std::move(at_output));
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
