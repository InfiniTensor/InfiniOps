#pragma once

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// Specialization of vLLM Qwen4 build_qsa_metadata_triton. The compressed
// cache and the four-row suffix ring share physical pages with paged KV.
class BuildQsaMetadata : public Operator<BuildQsaMetadata> {
 public:
  BuildQsaMetadata(const Tensor starts, const Tensor lengths,
                   const Tensor table, int64_t block_size,
                   Tensor owners, Tensor logical, Tensor visible,
                   Tensor compressed, Tensor state_slots, Tensor state_table,
                   Tensor work, Tensor pages) {
    const auto n = owners.numel(), b = lengths.numel();
    if (!b || !n || n > INT_MAX || b > n || block_size < 4 ||
        block_size % 4 || block_size > 4096 || starts.ndim() != 1 ||
        starts.numel() != b + 1 || lengths.ndim() != 1 ||
        table.ndim() != 2 || table.size(0) != b || !table.size(1) ||
        owners.ndim() != 1 || logical.shape() != owners.shape() ||
        visible.shape() != owners.shape() || compressed.shape() != owners.shape() ||
        state_slots.shape() != owners.shape() || state_table.ndim() != 2 ||
        state_table.size(0) != b || state_table.size(1) != 1 ||
        work.ndim() != 2 || work.size(0) != n || work.size(1) != 2 ||
        pages.ndim() != 2 || pages.size(0) != b ||
        !pages.size(1) || pages.size(1) > table.size(1))
      throw std::invalid_argument("build_qsa_metadata: invalid shapes");
    for (const auto& t : {starts, lengths, table, owners, visible, state_table,
                          work, pages})
      if (t.device() != starts.device() || t.dtype() != DataType::kInt32 ||
          !t.IsContiguous())
        throw std::invalid_argument("build_qsa_metadata: expected contiguous int32");
    for (const auto& t : {logical, compressed, state_slots})
      if (t.device() != starts.device() || t.dtype() != DataType::kInt64 ||
          !t.IsContiguous())
        throw std::invalid_argument("build_qsa_metadata: expected contiguous int64");
  }

  virtual void operator()(const Tensor starts, const Tensor lengths,
                          const Tensor table, int64_t block_size,
                          Tensor owners, Tensor logical, Tensor visible,
                          Tensor compressed, Tensor state_slots, Tensor state_table,
                          Tensor work, Tensor pages) const = 0;
};
}  // namespace infini::ops
