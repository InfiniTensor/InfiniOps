#pragma once
#include "operator.h"
#include "tensor.h"

namespace infini::ops {
// Pack contiguous [K/32,N/16,4,16,8] tiles to opaque BF16-sized storage.
// Status[0] counts excess vectors, status[1] counts mismatched vectors.
// The caller must discard the packed result if either count is nonzero.
class CompactBf16Weight : public Operator<CompactBf16Weight> {
 public:
  CompactBf16Weight(const Tensor tiles, Tensor packed, Tensor status) {
    if (tiles.ndim() != 5 || packed.ndim() != 5 ||
        tiles.device() != packed.device() ||
        tiles.device() != status.device() ||
        tiles.dtype() != DataType::kBFloat16 ||
        packed.dtype() != DataType::kBFloat16 ||
        status.dtype() != DataType::kInt32 || !tiles.IsContiguous() ||
        !packed.IsContiguous() || !status.IsContiguous() ||
        status.numel() != 2 || tiles.size(0) != packed.size(0) ||
        tiles.size(1) != packed.size(1) || tiles.size(2) != 4 ||
        tiles.size(3) != 16 || tiles.size(4) != 8 || packed.size(2) != 4 ||
        packed.size(3) != 16 || packed.size(4) != 7 || tiles.numel() == 0 ||
        tiles.numel() > 67108864 || tiles.numel() % 16384)
      throw std::invalid_argument("Invalid BF16 compaction buffers");
  }
  virtual void operator()(const Tensor tiles, Tensor packed,
                          Tensor status) const = 0;
};
}  // namespace infini::ops
