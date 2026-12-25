#ifndef INFINI_OPS_CPU_PAD_KERNEL_H_
#define INFINI_OPS_CPU_PAD_KERNEL_H_

#include <cstring>

#include "common/contract.h"
#include "common/op_utils/pad.h"
#include "native/cpu/ops/fill/fill.h"

namespace infini::ops {

template <>
class Operator<Pad, Device::Type::kCpu> : public Pad {
 public:
  using Pad::Pad;

  static bool supports(const Tensor input, const std::vector<int64_t>& pad,
                       const std::string& mode, std::optional<double>,
                       Tensor out) {
    return constant_pad::Supports(Device::Type::kCpu, input, pad, mode, out);
  }

  void operator()(const Tensor input, const std::vector<int64_t> pad,
                  const std::string mode, const std::optional<double> value,
                  Tensor out) const override {
    if (!supports(input, pad, mode, value, out))
      INFINI_OPS_INVALID("Unsupported CPU constant Pad layout");
    if (!out.numel()) return;
    if (out.numel() != input.numel()) {
      const auto scalar = value.value_or(0.0);
      Operator<Fill, Device::Type::kCpu> fill(out, scalar, out);
      fill(out, scalar, out);
    }
    if (!input.numel()) return;

    auto view = constant_pad::Interior(input, pad, out);
    auto* dst = static_cast<std::byte*>(view.data());
    const auto* src = static_cast<const std::byte*>(input.data());
    const auto width = input.size(input.ndim() - 1);
    const auto bytes = width * input.element_size();
    for (std::size_t row = 0; row < input.numel() / width; ++row) {
      std::size_t index = row, offset = 0;
      for (std::size_t axis = input.ndim() - 1; axis > 0; --axis) {
        offset += (index % input.size(axis - 1)) * view.stride(axis - 1);
        index /= input.size(axis - 1);
      }
      std::memcpy(dst + offset * input.element_size(), src + row * bytes,
                  bytes);
    }
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CPU_PAD_KERNEL_H_
