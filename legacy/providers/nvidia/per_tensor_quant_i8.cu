#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/per_tensor_i8/submission.h"

namespace infini::ops {
namespace {
class NvidiaPerTensorQuantI8 final : public PerTensorQuantI8 {
public:
  static bool supports(Tensor x, Tensor packed, Tensor scale,
                       const std::optional<Tensor> &zero, bool is_static) {
    return !zero && nvidia_per_tensor_i8_detail::supports(x, packed, scale, true, is_static);
  }

  NvidiaPerTensorQuantI8(Tensor x, Tensor packed, Tensor scale,
                         std::optional<Tensor> zero, bool is_static)
      : PerTensorQuantI8(x, packed, scale, zero, is_static),
        submission_(require_symmetric(x, zero), packed, scale, true, is_static),
        is_static_(is_static) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor x, Tensor packed, Tensor scale, std::optional<Tensor> zero,
                  bool is_static) const override {
    if (zero || is_static != is_static_)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    submission_.quantize(static_cast<cudaStream_t>(stream_), x, packed, scale, is_static);
  }

private:
  static const Tensor &require_symmetric(const Tensor &x, const std::optional<Tensor> &zero) {
    if (zero)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    return x;
  }

  nvidia_per_tensor_i8_detail::Submission submission_;
  bool is_static_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_per_tensor_quant_i8_0(Registry &registry) {
  compat::add_overload<PerTensorQuantI8, NvidiaPerTensorQuantI8, compat::PerTensorQuantI8Overload0>(
      registry, "PerTensorQuantI8", "lm.native.nvidia.per_tensor_quant_i8.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
