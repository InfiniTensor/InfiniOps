#pragma once

#include <stdexcept>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/prepare_qsa_visible_lengths_triton.py
class PrepareQsaVisibleLengths : public Operator<PrepareQsaVisibleLengths> {
 public:
  PrepareQsaVisibleLengths(const Tensor logical_positions, const Tensor seq_lens,
                  const Tensor token_to_req, Tensor visible_lengths,
                  const int64_t rows) {
    for (const auto& t : {logical_positions, seq_lens, token_to_req, visible_lengths}) {
      if (t.ndim() != 1 || t.device() != seq_lens.device() ||
          (t.dtype() != DataType::kInt32 && t.dtype() != DataType::kInt64))
        throw std::invalid_argument("invalid QSA visibility tensor");
    }
    if (rows < 0 || rows > INT32_MAX || !visible_lengths.IsContiguous() ||
        logical_positions.size(0) < static_cast<size_t>(rows) ||
        token_to_req.size(0) < static_cast<size_t>(rows) ||
        visible_lengths.size(0) < static_cast<size_t>(rows))
      throw std::invalid_argument("invalid QSA visibility rows");
  }

  virtual void operator()(const Tensor logical_positions, const Tensor seq_lens,
                  const Tensor token_to_req, Tensor visible_lengths,
                  const int64_t rows) const = 0;
};

}  // namespace infini::ops
