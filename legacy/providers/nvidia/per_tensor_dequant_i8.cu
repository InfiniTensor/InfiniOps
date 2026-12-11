#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/per_tensor_i8/submission.h"

namespace infini::ops {
namespace {
class NvidiaPerTensorDequantI8 final : public PerTensorDequantI8 {
public:
  static bool supports(Tensor x, Tensor packed, Tensor scale, const std::optional<Tensor> &zero) {
    return !zero && nvidia_per_tensor_i8_detail::supports(x, packed, scale, false);
  }

  NvidiaPerTensorDequantI8(Tensor x, Tensor packed, Tensor scale, std::optional<Tensor> zero)
      : PerTensorDequantI8(x, packed, scale, zero),
        submission_(require_symmetric(x, zero), packed, scale, false) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor x, Tensor packed, Tensor scale, std::optional<Tensor> zero) const override {
    if (zero)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    submission_.dequantize(static_cast<cudaStream_t>(stream_), x, packed, scale);
  }

private:
  static const Tensor &require_symmetric(const Tensor &x, const std::optional<Tensor> &zero) {
    if (zero)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    return x;
  }

  nvidia_per_tensor_i8_detail::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_per_tensor_dequant_i8_0(Registry &registry) {
  compat::add_overload<PerTensorDequantI8, NvidiaPerTensorDequantI8, compat::PerTensorDequantI8Overload0>(
      registry, "PerTensorDequantI8", "lm.native.nvidia.per_tensor_dequant_i8.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
