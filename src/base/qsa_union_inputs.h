#pragma once

#include <limits>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, csrc/torch_binding.cpp, _C_ascend::qsa_union_inputs.
// The caller supplies the three int32 outputs in the upstream tuple order.
class QsaUnionInputs : public Operator<QsaUnionInputs> {
 public:
  QsaUnionInputs(const Tensor compact_indices, const Tensor visible_lengths,
                 const Tensor group_row_map, Tensor union_idx,
                 Tensor union_count, Tensor exact_mask) {
    for (const auto& t : {compact_indices, visible_lengths, group_row_map,
                          union_idx, union_count, exact_mask}) {
      if (t.device() != compact_indices.device() ||
          t.dtype() != DataType::kInt32 || !t.IsContiguous())
        throw std::invalid_argument("qsa_union_inputs requires contiguous int32 tensors");
    }
    if (compact_indices.ndim() != 2 || compact_indices.size(1) <= 3 ||
        visible_lengths.ndim() != 1 ||
        visible_lengths.size(0) != compact_indices.size(0) ||
        group_row_map.ndim() != 2 || group_row_map.size(1) != 8)
      throw std::invalid_argument("qsa_union_inputs invalid input shape");
    const size_t k = compact_indices.size(1) - 3;
    const size_t sorted = k + (k < 512);
    if ((sorted & (sorted - 1)) || k >= std::numeric_limits<size_t>::max() / 32)
      throw std::invalid_argument("qsa_union_inputs invalid packed width");
    const size_t n = group_row_map.size(0);
    const size_t width = 8 * (k + 1);
    if (union_idx.shape() != Tensor::Shape{1, n, width} ||
        union_count.shape() != Tensor::Shape{1, n} ||
        exact_mask.shape() != Tensor::Shape{1, n, width * 4})
      throw std::invalid_argument("qsa_union_inputs invalid output shape");
  }

  virtual void operator()(const Tensor compact_indices, const Tensor visible_lengths,
                          const Tensor group_row_map, Tensor union_idx,
                          Tensor union_count, Tensor exact_mask) const = 0;
};

}  // namespace infini::ops
