#pragma once
#include <climits>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Per-row E2M1, low nibble first, then one scale byte per block.
// 16 uses E4M3FN; 32 uses UE8M0. Skip invalid destinations; valid ids must be
// unique.
class PackFp4Rows : public Operator<PackFp4Rows> {
 public:
  PackFp4Rows(const Tensor rows, const Tensor ids, int64_t block_size,
              Tensor packed) {
    if ((block_size != 16 && block_size != 32) || rows.ndim() != 2 ||
        !rows.size(1) || rows.size(1) > INT_MAX || rows.size(1) % block_size ||
        rows.dtype() != DataType::kBFloat16 || ids.ndim() != 1 ||
        ids.size(0) != rows.size(0) || ids.dtype() != DataType::kInt32 ||
        packed.ndim() != 2 || packed.size(0) > INT_MAX ||
        packed.size(1) != rows.size(1) / 2 + rows.size(1) / block_size ||
        packed.dtype() != DataType::kUInt8)
      throw std::invalid_argument(
          "PackFp4Rows expects BF16 [R,D], I32 [R], block 16 or 32 and U8 "
          "[N,D/2+D/block]");
    for (const auto& t : {rows, ids, packed})
      if (!t.IsContiguous() || t.device() != rows.device())
        throw std::invalid_argument(
            "PackFp4Rows requires contiguous storage on one device");
  }
  virtual void operator()(const Tensor rows, const Tensor ids,
                          int64_t block_size, Tensor packed) const = 0;
};
}  // namespace infini::ops
