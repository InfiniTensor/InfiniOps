#include <infini/ops/compat/generated.h>
#include "../../../providers/cpu/native/fused_add_rms_norm/submission.h"

namespace infini::ops {
namespace {
class CpuResidual final : public FusedAddRmsNorm {
public:
  using FusedAddRmsNorm::FusedAddRmsNorm;
  static bool supports(const Tensor &input, const Tensor &residual,
                       const std::optional<Tensor> &weight, float epsilon) {
    if (input.ndim() < 2 || input.device().index() ||
        !cpu::ResidualNorm::validate(Context(input.device()), {input, residual, weight},
                                     {epsilon}, true)) return false;
    if (input.stride(-1) != 1 || residual.stride(-1) != 1 ||
        (weight && weight->stride(0) != 1)) return false;
    for (const auto *t : {&input, &residual}) {
      for (size_t i = 0; i + 2 < t->ndim(); ++i) {
        const size_t stride = t->stride(i + 1);
        if ((stride && t->size(i + 1) > SIZE_MAX / stride) ||
            size_t(t->stride(i)) != t->size(i + 1) * stride) return false;
      }
    }
    return true;
  }
  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float epsilon) const override {
    if (!supports(input, residual, weight, epsilon))
      throw std::invalid_argument("invalid CPU residual RMS binding");
    cpu::submit_residual_norm({input, residual, weight}, epsilon);
  }
};

void install_cpu_residual(sdk::Registry &registry) {
  compat::add_overload<FusedAddRmsNorm, CpuResidual, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", "legacy.cpu.fused_add_rms_norm", Device::Type::kCpu, 0);
}
} // namespace
} // namespace infini::ops
struct legacy_cpu_residual_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    install_cpu_residual(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, legacy_cpu_residual_norm)
