#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>
#include <string>

namespace infini::ops::cuda_style {

inline Support embedding_domain(const Tensor &indices, const Tensor &weight,
                                bool renorm,
                                const char *implementation = "pinned NVIDIA Embedding") {
  if (indices.dtype() != DataType::kInt32 && indices.dtype() != DataType::kInt64)
    return Support::No(std::string(implementation) + " requires signed indices");
  constexpr auto max_flat_index_count =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (indices.numel() > max_flat_index_count ||
      (renorm && (indices.numel() > std::numeric_limits<std::int32_t>::max() ||
                  weight.size(0) > max_flat_index_count)))
    return Support::No(std::string(implementation) + " exceeds the kernel index range");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style
