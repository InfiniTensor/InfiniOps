#ifndef INFINI_OPS_BASE_BLOCK_QUANT_DEQUANT_H_
#define INFINI_OPS_BASE_BLOCK_QUANT_DEQUANT_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// QAT helper: last-axis groups, UE8M0 power-of-two scales,
// round-to-nearest-even. Input/output are contiguous BF16 or FP32 with the same
// shape/dtype. Exact in-place use is supported; partially overlapping views are
// not.
class BlockQuantDequant : public Operator<BlockQuantDequant> {
 public:
  static bool supports(const Tensor input, const std::string& format,
                       const int64_t group_size, const Tensor out) {
    const bool valid_group =
        (format == "e4m3" && (group_size == 64 || group_size == 128)) ||
        (format == "e2m1" && group_size == 32);
    return valid_group && input.ndim() > 0 && input.size(-1) > 0 &&
           input.size(-1) % group_size == 0 && input.shape() == out.shape() &&
           input.dtype() == out.dtype() && input.device() == out.device() &&
           input.IsContiguous() && out.IsContiguous() &&
           (input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat32);
  }

  BlockQuantDequant(const Tensor input, const std::string format,
                    const int64_t group_size, Tensor out) {
    assert(supports(input, format, group_size, out));
    CheckAlias(input, out);
  }

  virtual void operator()(const Tensor input, const std::string format,
                          const int64_t group_size, Tensor out) const = 0;

 protected:
  static void CheckAlias(const Tensor input, const Tensor out) {
    const auto a = reinterpret_cast<uintptr_t>(input.data());
    const auto b = reinterpret_cast<uintptr_t>(out.data());
    const auto bytes = input.numel() * kDataTypeToSize.at(input.dtype());
    if (a != b && a < b + bytes && b < a + bytes)
      throw std::invalid_argument("QDQ does not support partial overlap");
  }
};
}  // namespace infini::ops
#endif
