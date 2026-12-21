#pragma once
#include <stdexcept>

#include "operator.h"

namespace infini::ops {
// Simulate E4M3FN or E2M1 activations with one power-of-two scale per
// 32 consecutive channels. The BF16 result may alias the input.
class BlockFakeQuant : public Operator<BlockFakeQuant> {
 public:
  BlockFakeQuant(const Tensor x, int64_t bits, Tensor out) {
    if ((bits != 4 && bits != 8) || x.ndim() != 2 || !x.size(1) ||
        x.size(1) % 32 || x.dtype() != DataType::kBFloat16 ||
        x.shape() != out.shape() || out.dtype() != x.dtype() ||
        !x.IsContiguous() || !out.IsContiguous() || x.device() != out.device())
      throw std::invalid_argument(
          "BlockFakeQuant requires matching contiguous BF16 [rows, 32*k] "
          "tensors on the same device and 4 or 8 bits.");
  }
  virtual void operator()(const Tensor x, int64_t bits, Tensor out) const = 0;
};
}  // namespace infini::ops
