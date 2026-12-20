#pragma once
#include "base/grouped_int8_scaled_mm.h"

namespace infini::ops {
template <>
class Operator<GroupedInt8ScaledMm, Device::Type::kMoore>
    : public GroupedInt8ScaledMm {
 public:
  using GroupedInt8ScaledMm::GroupedInt8ScaledMm;
  using GroupedInt8ScaledMm::operator();
  bool capture_safe() const override { return true; }
  static bool supports(Tensor a, Tensor b, Tensor sa, Tensor sb,
                       std::optional<Tensor> offsets, Tensor out) {
    return supports(a, b, sa, sb, offsets, std::nullopt, out);
  }
  static bool supports(Tensor a, Tensor b, Tensor sa, Tensor sb,
                       std::optional<Tensor> offsets,
                       std::optional<int64_t> max_m, Tensor out) {
    const auto valid = [&](Tensor t, DataType dt) {
      return t.device() == out.device() &&
             t.device().type() == Device::Type::kMoore && t.dtype() == dt &&
             t.data() && t.IsContiguous() && t.numel() > 0;
    };
    return offsets && valid(*offsets, DataType::kInt32) &&
           valid(a, DataType::kInt8) && valid(b, a.dtype()) &&
           valid(sa, DataType::kFloat32) && valid(sb, sa.dtype()) &&
           valid(out, DataType::kBFloat16) && a.ndim() == 2 && b.ndim() == 3 &&
           offsets->ndim() == 1 && offsets->numel() == b.size(0) + 1 &&
           b.size(0) <= 256 && a.size(0) <= 256 && b.size(1) <= 16384 &&
           a.size(1) <= 16384 && a.size(1) % 16 == 0 &&
           b.size(2) == a.size(1) && sa.numel() == a.size(0) &&
           sb.numel() == b.size(0) * b.size(1) &&
           out.shape() == Tensor::Shape{a.size(0), b.size(1)} &&
           (!max_m || (*max_m > 0 && *max_m <= a.size(0))) &&
           ((reinterpret_cast<uintptr_t>(a.data()) |
             reinterpret_cast<uintptr_t>(b.data())) %
                16 ==
            0);
  }
  void operator()(Tensor a, Tensor b, Tensor sa, Tensor sb,
                  std::optional<Tensor> offsets, std::optional<int64_t> max_m,
                  Tensor out) const override;
};
}  // namespace infini::ops
