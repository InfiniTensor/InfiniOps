#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/gemm/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuGemm final : public Gemm {
 public:
  using Gemm::Gemm;
  using Gemm::operator();

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
                  std::optional<float> beta, std::optional<int> trans_a,
                  std::optional<int> trans_b, Tensor y) const override {
    (void)EffectiveBeta(c, beta);
    const auto dtype = y.dtype();
    if (!detail::ListContains(dtype, AllFloatTypes{}))
      DispatchFunc<AllFloatTypes>(dtype, [](auto) {}, "`Operator<Gemm, Device::Type::kCpu>::operator()`");
    const auto layout = cpu::gemm_layout(batch_count_, m_, n_, k_, a_strides_, b_strides_, y_strides_,
                                        trans_a.value_or(trans_a_), trans_b.value_or(trans_b_));
    cpu::submit_gemm(a.data(), b.data(), y.data(), dtype, alpha.value_or(alpha_), layout);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_gemm_0(Registry &registry) {
  constexpr auto id = "lm.native.cpu.gemm.0";
  compat::add_overload<Gemm, CpuGemm, compat::GemmOverload0>(
      registry, "Gemm", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Gemm, CpuGemm, compat::GemmOverload1>(
      registry, "Gemm", id, device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
