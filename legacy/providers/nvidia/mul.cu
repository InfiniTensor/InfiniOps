#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "binary_metadata.h"
#include "../../../providers/common/cuda_style/mul/submission.h"
#include "../../../providers/nvidia/cuda/mul/scalar_submission.h"

#include <variant>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;
using TensorSubmission = cuda_style::MulSubmission<Backend, nvidia::LegacyBinaryMetadata>;
using cuda_style::mul_scalar::ScalarSubmission;

class NvidiaMul final : public Mul {
public:
  NvidiaMul(Tensor input, Tensor other, Tensor out)
      : Mul(input, other, out),
        submission_(std::in_place_type<TensorSubmission>, out, input_strides_, other_strides_,
                    is_input_contiguous_, is_other_contiguous_) {}

  NvidiaMul(Tensor input, double alpha, Tensor out)
      : Mul(input, alpha, out),
        submission_(std::in_place_type<ScalarSubmission>, input, alpha, out) {}

  static bool supports(Tensor input, double alpha, Tensor out) {
    return ScalarSubmission::supports(input, alpha, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    const auto *tensor = std::get_if<TensorSubmission>(&submission_);
    if (!tensor)
      throw std::invalid_argument("Mul prepared for a scalar operand");
    tensor->run(static_cast<Backend::Stream>(stream_), input.data(), other.data(), out.data());
  }

  void operator()(Tensor input, double alpha, Tensor out) const override {
    const auto *scalar = std::get_if<ScalarSubmission>(&submission_);
    if (!scalar)
      throw std::invalid_argument("Mul prepared for tensor operands");
    scalar->Run(input, alpha, out, static_cast<Backend::Stream>(stream_));
  }

private:
  std::variant<TensorSubmission, ScalarSubmission> submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_mul_0(Registry &registry) {
  constexpr auto id = "lm.native.nvidia.mul.0";
  compat::add_overload<Mul, NvidiaMul, compat::MulOverload0>(
      registry, "Mul", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Mul, NvidiaMul, compat::MulOverload1>(
      registry, "Mul", id, device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
