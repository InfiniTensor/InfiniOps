#include "../../common/direct_registration.h"

#include "dispatcher.h"
#include "../../../providers/cpu/native/gemm/submission.h"

namespace infini::ops {
namespace {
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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(cpu_gemm_0, CpuGemm, compat::GemmOverload1)
