#ifndef INFINI_OPS_BASE_BLOCK_DEQUANT_H_
#define INFINI_OPS_BASE_BLOCK_DEQUANT_H_

#include "operator.h"

namespace infini::ops {
// Byte-backed E4M3 [M,N] or low-nibble-first E2M1 [M,N/2] -> FP32 [M,N].
// Scales are raw E8M0 bytes or F32 with ceil-divided
// [M/block_rows,N/block_cols] shape.
class BlockDequant : public Operator<BlockDequant> {
 public:
  BlockDequant(const Tensor input, const Tensor scale, const std::string format,
               const std::vector<int64_t> block_shape, Tensor out) {
    if (block_shape.size() != 2 || block_shape[0] < 1 || block_shape[1] < 1 ||
        (format != "e4m3" && format != "e2m1") || out.ndim() != 2)
      throw std::invalid_argument(
          "BlockDequant requires E4M3/E2M1 and 2D block shape");
    const auto m = out.size(0), n = out.size(1);
    if (!n || (format == "e2m1" && n % 2) ||
        input.shape() != Tensor::Shape{m, format == "e2m1" ? n / 2 : n} ||
        scale.shape() !=
            Tensor::Shape{(m + block_shape[0] - 1) / block_shape[0],
                          (n + block_shape[1] - 1) / block_shape[1]} ||
        out.dtype() != DataType::kFloat32)
      throw std::invalid_argument("BlockDequant matrix/scale shape mismatch");
    if ((input.dtype() != DataType::kUInt8 &&
         input.dtype() != DataType::kInt8) ||
        (scale.dtype() != DataType::kUInt8 &&
         scale.dtype() != DataType::kInt8 &&
         scale.dtype() != DataType::kFloat32))
      throw std::invalid_argument(
          "BlockDequant requires byte input and E8M0/F32 scales");
    for (const auto t : {input, scale})
      if (t.device() != out.device() || !t.IsContiguous())
        throw std::invalid_argument(
            "BlockDequant requires contiguous inputs on the output device");
    if (!out.IsContiguous())
      throw std::invalid_argument("BlockDequant output must be contiguous");
    CheckAlias(input, scale, out);
  }
  virtual void operator()(const Tensor input, const Tensor scale,
                          const std::string format,
                          const std::vector<int64_t> block_shape,
                          Tensor out) const = 0;

 protected:
  static void CheckAlias(const Tensor input, const Tensor scale,
                         const Tensor out) {
    const auto a = reinterpret_cast<uintptr_t>(out.data());
    for (const auto t : {input, scale}) {
      const auto b = reinterpret_cast<uintptr_t>(t.data());
      const auto bytes = t.numel() * (t.dtype() == DataType::kFloat32 ? 4 : 1);
      if (out.numel() && bytes && a < b + bytes && b < a + 4 * out.numel())
        throw std::invalid_argument(
            "BlockDequant output must not alias inputs");
    }
  }
};
}  // namespace infini::ops
#endif
