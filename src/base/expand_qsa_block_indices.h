#ifndef INFINI_OPS_BASE_EXPAND_QSA_BLOCK_INDICES_H_
#define INFINI_OPS_BASE_EXPAND_QSA_BLOCK_INDICES_H_

#include <climits>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class ExpandQsaBlockIndices : public Operator<ExpandQsaBlockIndices> {
 public:
  ExpandQsaBlockIndices(const Tensor block_indices,
                        const Tensor query_positions,
                        const Tensor visible_blocks, int64_t compress_ratio,
                        int64_t token_topk, Tensor out) {
    if (compress_ratio <= 0 || token_topk <= 0 || token_topk % compress_ratio ||
        token_topk > INT_MAX - compress_ratio || block_indices.ndim() != 2 ||
        block_indices.size(0) != query_positions.numel() ||
        block_indices.size(1) != token_topk / compress_ratio ||
        visible_blocks.shape() != query_positions.shape() || out.ndim() != 2 ||
        out.size(0) != block_indices.size(0) ||
        out.size(1) != token_topk + compress_ratio)
      throw std::invalid_argument(
          "expand_qsa_block_indices: invalid dimensions");
    for (const auto& t : {block_indices, query_positions, visible_blocks, out})
      if (t.device() != out.device() || !t.IsContiguous() ||
          (t.dtype() != DataType::kInt32 && t.dtype() != DataType::kInt64))
        throw std::invalid_argument(
            "expand_qsa_block_indices: expected contiguous integer tensors");
  }

  virtual void operator()(const Tensor block_indices,
                          const Tensor query_positions,
                          const Tensor visible_blocks, int64_t compress_ratio,
                          int64_t token_topk, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_EXPAND_QSA_BLOCK_INDICES_H_
