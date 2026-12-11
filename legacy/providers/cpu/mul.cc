#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/cpu/native/mul/submission.h"

namespace infini::ops {
namespace {
class CpuMul final : public Mul {
 public:
  CpuMul(Tensor input, Tensor other, Tensor out) : Mul{input, other, out} {}
  CpuMul(Tensor input, double alpha, Tensor out)
      : Mul{input, alpha, out}, scalar_(std::in_place, input, alpha, out) {}

  static bool supports(const Tensor input, double, Tensor out) {
    return cpu::ScalarMul::supports(input, out);
  }

  void operator()(Tensor input, double alpha, Tensor out) const override {
    if (!scalar_)
      throw std::invalid_argument("Mul prepared for tensor operands");
    scalar_->run(input, alpha, out);
  }

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    if (scalar_mode_)
      throw std::invalid_argument("Mul prepared for a scalar operand");
    cpu::submit_mul(input.data(), other.data(), out.data(), out_type_, output_size_, ndim_,
                    {out_shape_.data(), input_strides_.data(), other_strides_.data(), out_strides_.data(),
                     is_input_contiguous_, is_other_contiguous_, is_out_contiguous_});
  }
 private:
  std::optional<cpu::ScalarMul> scalar_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_mul_0(Registry &registry) {
  constexpr auto id = "lm.native.cpu.mul.0";
  constexpr auto device = Device::Type::kCpu;
  compat::add_overload<Mul, CpuMul, compat::MulOverload0>(
      registry, "Mul", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Mul, CpuMul, compat::MulOverload1>(
      registry, "Mul", id, device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
