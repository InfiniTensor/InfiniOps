#pragma once
#include <climits>
#include <optional>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Select block IDs by maximum (pin the last visible block), or token IDs by
// score. For compact token scores, blocks supplies the ordered original block
// IDs; lengths always counts original positions. -1 blocks are padding.
// Output in position order, breaking ties by column and padding with -1.
class RaggedBlockTopk : public Operator<RaggedBlockTopk> {
 public:
  RaggedBlockTopk(const Tensor scores, const Tensor lengths,
                  std::optional<Tensor> blocks, int64_t block_size,
                  bool select_blocks, Tensor out) {
    if (scores.ndim() != 2 || scores.dtype() != DataType::kFloat32 ||
        scores.size(0) > INT_MAX || scores.size(1) > INT_MAX ||
        lengths.ndim() != 1 || lengths.size(0) != scores.size(0) ||
        lengths.dtype() != DataType::kInt32 || block_size <= 0 ||
        block_size > INT_MAX || out.ndim() != 2 ||
        out.size(0) != scores.size(0) || out.size(1) > INT_MAX ||
        out.dtype() != DataType::kInt32)
      throw std::invalid_argument(
          "RaggedBlockTopk expects F32 [T,N], I32 [T], positive block size and "
          "I32 [T,K]");
    for (const auto& t : {scores, lengths, out})
      if (!t.IsContiguous() || t.device() != scores.device())
        throw std::invalid_argument(
            "RaggedBlockTopk requires contiguous inputs on one device");
    if (blocks &&
        (select_blocks || blocks->ndim() != 2 ||
         blocks->size(0) != out.size(0) ||
         blocks->size(1) != (scores.size(1) + block_size - 1) / block_size ||
         blocks->dtype() != DataType::kInt32 ||
         blocks->device() != scores.device() || !blocks->IsContiguous()))
      throw std::invalid_argument("invalid compact block IDs");
  }
  virtual void operator()(const Tensor scores, const Tensor lengths,
                          std::optional<Tensor> blocks, int64_t block_size,
                          bool select_blocks, Tensor out) const = 0;
};
}  // namespace infini::ops
