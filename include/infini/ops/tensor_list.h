#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops {
using TensorListMetadata = std::vector<TensorMetadata>;
inline TensorListMetadata tensor_list_metadata(const std::vector<Tensor> &tensors) {
  TensorListMetadata result;
  result.reserve(tensors.size());
  for (const auto &tensor : tensors) result.emplace_back(tensor);
  return result;
}
inline bool matches_tensor_list_metadata(const std::vector<Tensor> &tensors,
                                          const TensorListMetadata &stored) {
  if (tensors.size() != stored.size()) return false;
  for (std::size_t i = 0; i < tensors.size(); ++i)
    if (tensors[i].shape() != stored[i].shape || tensors[i].strides() != stored[i].strides ||
        tensors[i].dtype() != stored[i].dtype || tensors[i].device() != stored[i].device)
      return false;
  return true;
}
} // namespace infini::ops
