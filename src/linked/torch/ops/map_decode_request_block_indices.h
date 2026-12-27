#ifndef INFINI_OPS_LINKED_TORCH_OPS_MAP_DECODE_REQUEST_BLOCK_INDICES_H_
#define INFINI_OPS_LINKED_TORCH_OPS_MAP_DECODE_REQUEST_BLOCK_INDICES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/map_decode_request_block_indices.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchMapDecodeRequestBlockIndices
    : public ::infini::ops::MapDecodeRequestBlockIndices {
 public:
  using ::infini::ops::MapDecodeRequestBlockIndices::
      MapDecodeRequestBlockIndices;
  using ::infini::ops::MapDecodeRequestBlockIndices::operator();

  void operator()(const Tensor req_id, const Tensor block_table,
                  const Tensor token_indices, const int64_t block_size,
                  Tensor output) const override {
    ValidateCallMetadata(req_id, block_table, token_indices, block_size,
                         output);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_req_id = ToAten(req_id, req_id_metadata_);
    auto at_block_table = ToAten(block_table, block_table_metadata_);
    auto at_token_indices = ToAten(token_indices, token_indices_metadata_);
    auto at_output = ToAten(output, output_metadata_);
    Backend::Call(std::move(at_req_id), std::move(at_block_table),
                  std::move(at_token_indices), block_size,
                  std::move(at_output));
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
