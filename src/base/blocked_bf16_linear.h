#pragma once
#include "operator.h"
#include "tensor.h"

namespace infini::ops {
// Weight tiles are [K/32, N/16, 4, 16, 8] in BF16.
// CompactBf16Weight uses the same axes with a final storage width of 7.
// A residual and norm vector select add + RMSNorm. A double-width input selects
// SwiGLU.
class BlockedBf16Linear : public Operator<BlockedBf16Linear> {
 public:
  BlockedBf16Linear(const Tensor input, const Tensor weight,
                    const std::optional<Tensor> residual,
                    const std::optional<Tensor> norm, const float eps,
                    Tensor out) {
    auto check = [](bool ok) {
      if (!ok) throw std::invalid_argument("Invalid blocked BF16 projection");
    };
    auto valid = [&](const Tensor t) {
      return t.device() == input.device() && t.IsContiguous() &&
             t.dtype() == DataType::kBFloat16;
    };
    check(valid(input) && valid(weight) && valid(out) && input.ndim() == 2 &&
          out.ndim() == 2 && weight.ndim() == 5);
    const auto m = input.size(0), k = weight.size(0) * 32,
               n = weight.size(1) * 16;
    check(m > 0 && m <= 65536 && out.size(0) == m && out.size(1) == n &&
          weight.size(2) == 4 && weight.size(3) == 16 &&
          (weight.size(4) == 8 || weight.size(4) == 7));
    check((k == 8192 && (n == 3072 || n == 7424)) ||
          (n == 8192 && (k == 3712 || k == 1024)));
    check(input.size(1) == k ||
          (k == 3712 && input.size(1) == 2 * k && m <= 16));
    check(bool(residual) == bool(norm));
    if (residual)
      check(m <= 16 && k == 8192 && eps > 0.0f && valid(*residual) &&
            valid(*norm) && residual->shape() == input.shape() &&
            norm->ndim() == 1 && norm->size(0) == k);
    bytes_ =
        m > 16 ? 2 * k * n : (residual || input.size(1) != k ? 2 * m * k : 0);
    if (weight.size(4) == 7 && (m == 4 || m == 16) && k == 8192) {
      // Tiled inputs and FP32 partial sums share one stream reservation.
      const auto splits = m == 4 ? 4 : 2;
      bytes_ = 2 * m * k + (n == 7424 ? splits * m * n * sizeof(float) : 0);
    }
  }
  virtual void operator()(const Tensor input, const Tensor weight,
                          const std::optional<Tensor> residual,
                          const std::optional<Tensor> norm, const float eps,
                          Tensor out) const = 0;
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

 private:
  std::size_t bytes_;
};
}  // namespace infini::ops
