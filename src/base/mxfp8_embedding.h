#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Decode E4M3FN rows with one UE8M0 scale per 32 columns. Nonlocal IDs
// yield zero, so row shards can be combined by summation.
class Mxfp8Embedding : public Operator<Mxfp8Embedding> {
 public:
  Mxfp8Embedding(const Tensor ids, const Tensor table, const Tensor scales,
                 int64_t first, Tensor out) {
    if (ids.ndim() != 1 || ids.dtype() != DataType::kInt64 ||
        table.ndim() != 2 || table.dtype() != DataType::kUInt8 ||
        !table.size(1) || table.size(1) % 32 || first < 0 ||
        scales.ndim() != 2 || scales.dtype() != DataType::kUInt8 ||
        scales.size(0) != table.size(0) ||
        scales.size(1) != table.size(1) / 32 || out.ndim() != 2 ||
        out.size(0) != ids.numel() || out.size(1) != table.size(1) ||
        out.dtype() != DataType::kBFloat16)
      throw std::invalid_argument(
          "Mxfp8Embedding expects I64 ids, byte [N,D] and [N,D/32], BF16 "
          "output");
    for (const auto& t : {ids, table, scales, out})
      if (!t.IsContiguous() || t.device() != ids.device())
        throw std::invalid_argument("Mxfp8Embedding: invalid layout/device");
  }
  virtual void operator()(const Tensor ids, const Tensor table,
                          const Tensor scales, int64_t first,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
