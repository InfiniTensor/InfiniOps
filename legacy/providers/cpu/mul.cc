#include "../../common/direct_registration.h"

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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(cpu_mul_0, CpuMul, compat::MulOverload1)
