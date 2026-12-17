#ifndef INFINI_OPS_BASE_DECODE_E8M0_H_
#define INFINI_OPS_BASE_DECODE_E8M0_H_

#include "operator.h"

namespace infini::ops {
// Raw exponent bytes -> FP32 scale; byte 255 is NaN, byte 0 is 2^-127.
class DecodeE8m0 : public Operator<DecodeE8m0> {
 public:
  DecodeE8m0(const Tensor input, Tensor out) {
    if ((input.dtype() != DataType::kUInt8 &&
         input.dtype() != DataType::kInt8) ||
        out.dtype() != DataType::kFloat32 || input.shape() != out.shape() ||
        input.device() != out.device() || !input.IsContiguous() ||
        !out.IsContiguous())
      throw std::invalid_argument(
          "DecodeE8m0 requires contiguous byte input/FP32 output");
    CheckAlias(input, out);
  }
  virtual void operator()(const Tensor input, Tensor out) const = 0;

 protected:
  static void CheckAlias(const Tensor input, const Tensor out) {
    const auto a = reinterpret_cast<uintptr_t>(input.data());
    const auto b = reinterpret_cast<uintptr_t>(out.data());
    if (input.numel() && a < b + 4 * out.numel() && b < a + input.numel())
      throw std::invalid_argument("DecodeE8m0 input/output must not overlap");
  }
};
}  // namespace infini::ops
#endif
