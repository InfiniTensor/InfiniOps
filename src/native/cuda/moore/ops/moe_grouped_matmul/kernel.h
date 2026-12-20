#pragma once
#include "base/moe_grouped_matmul.h"
namespace infini::ops {
// Device INT32 cumulative ends, FP32 per-channel and per-token scales.
// This provider only handles the two small, contiguous Qwen TP8 projections.
template <>
class Operator<MoeGroupedMatmul, Device::Type::kMoore>
    : public MoeGroupedMatmul {
 public:
  Operator(Tensor x, Tensor w, std::optional<Tensor> sw,
           std::optional<Tensor> sx, Tensor ends, int64_t type, Tensor out)
      : MoeGroupedMatmul(x, w, sw, sx, ends, type, out),
        bytes_(w.ndim() == 3 && w.size(1) == 384
                   ? out.numel() * 8 * sizeof(int32_t)
                   : 0) {}
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }
  static bool supports(Tensor x, Tensor w, std::optional<Tensor> sw,
                       std::optional<Tensor> sx, Tensor ends, int64_t type,
                       Tensor out) {
    const auto valid = [&](Tensor t, DataType dt) {
      return t.device() == out.device() &&
             t.device().type() == Device::Type::kMoore && t.dtype() == dt &&
             t.data() && t.IsContiguous() && t.numel() > 0;
    };
    return type == 0 && sw && sx && valid(*sw, DataType::kFloat32) &&
           valid(*sx, DataType::kFloat32) && valid(x, DataType::kInt8) &&
           valid(w, DataType::kInt8) && valid(out, DataType::kBFloat16) &&
           valid(ends, DataType::kInt32) &&
           ends.shape() == Tensor::Shape{128} && x.ndim() == 2 &&
           x.size(0) <= 256 && w.ndim() == 3 && w.size(0) == 128 &&
           ((w.size(1) == 384 && w.size(2) == 4096) ||
            (w.size(1) == 4096 && w.size(2) == 192)) &&
           x.size(1) == w.size(2) && sx->numel() == x.size(0) &&
           sw->numel() == 128 * w.size(1) &&
           out.shape() == Tensor::Shape{x.size(0), w.size(1)} &&
           (reinterpret_cast<uintptr_t>(x.data()) |
            reinterpret_cast<uintptr_t>(w.data())) %
                   16 ==
               0;
  }
  void operator()(Tensor x, Tensor w, std::optional<Tensor> sw,
                  std::optional<Tensor> sx, Tensor ends, int64_t type,
                  Tensor out) const override;

 private:
  size_t bytes_;
};
}  // namespace infini::ops
