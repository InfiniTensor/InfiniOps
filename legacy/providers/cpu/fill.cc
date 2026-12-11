#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/cpu/native/fill/submission.h"

#include <cmath>

namespace infini::ops {
namespace {
class CpuFill final : public Fill {
 public:
  static bool supports(const Tensor input, double value, Tensor out) {
    return input.device().type() == Device::Type::kCpu && Fill::supports(input, value, out) &&
           valid_output(out);
  }
  static bool supports(const Tensor, const Tensor, Tensor) { return false; }

  CpuFill(Tensor input, double value, Tensor out) : Fill{input, value, out} {
    if (!supports(input, value, out))
      throw std::invalid_argument("CPU Fill requires valid scalar fill metadata");
  }
  CpuFill(Tensor input, Tensor value, Tensor out) : Fill{input, value, out} {
    throw std::invalid_argument("CPU Fill does not supply a Tensor-valued provider");
  }

  void operator()(Tensor input, double value, Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ ||
        out.device().index() != device_index_ ||
        !(value == value_ || (std::isnan(value) && std::isnan(value_))) ||
        !supports(input, value, out))
      throw std::invalid_argument("CPU Fill metadata/value changed after Make");
    cpu::submit_fill(value, out);
  }
  void operator()(Tensor, Tensor, Tensor) const override {
    throw std::invalid_argument("CPU Fill does not supply a Tensor-valued provider");
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_fill_0(Registry &registry) {
  compat::add_overload<Fill, CpuFill, compat::FillOverload0>(
      registry, "Fill", "lm.native.cpu.fill.0", Device::Type::kCpu, 0, compat::legacy_interface_only);
  compat::add_overload<Fill, CpuFill, compat::FillOverload1>(
      registry, "Fill", "lm.native.cpu.fill.0", Device::Type::kCpu, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
