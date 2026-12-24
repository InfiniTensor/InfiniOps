#pragma once

#include <stdexcept>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/prepare_qsa_visible_lengths_triton.py
class PrepareQsaLengths : public Operator<PrepareQsaLengths> {
 public:
  PrepareQsaLengths(const Tensor lengths, const Tensor query_start_loc,
                  Tensor compressed_lengths, Tensor residual_lengths,
                  Tensor cu_seqlens_q, const int64_t requests,
                  const int64_t rows, const int64_t compress_ratio) {
    for (const auto& t : {lengths, query_start_loc, compressed_lengths,
                          residual_lengths, cu_seqlens_q}) {
      if (t.ndim() != 1 || !t.IsContiguous() || t.device() != lengths.device() ||
          (t.dtype() != DataType::kInt32 && t.dtype() != DataType::kInt64))
        throw std::invalid_argument("invalid QSA length tensor");
    }
    if (requests < 0 || rows < 0 || rows > INT32_MAX || requests > INT32_MAX ||
        compress_ratio <= 0 || compress_ratio > INT32_MAX ||
        lengths.size(0) < static_cast<size_t>(requests) ||
        compressed_lengths.size(0) < static_cast<size_t>(requests) ||
        residual_lengths.size(0) < static_cast<size_t>(requests) ||
        query_start_loc.size(0) <= static_cast<size_t>(requests) ||
        cu_seqlens_q.size(0) <= static_cast<size_t>(requests))
      throw std::invalid_argument("invalid QSA request count or compression");
  }

  virtual void operator()(const Tensor lengths, const Tensor query_start_loc,
                  Tensor compressed_lengths, Tensor residual_lengths,
                  Tensor cu_seqlens_q, const int64_t requests,
                  const int64_t rows, const int64_t compress_ratio) const = 0;
};

}  // namespace infini::ops
