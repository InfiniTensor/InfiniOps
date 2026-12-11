#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/rms_norm/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuRmsNorm final : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;

  void operator()(Tensor input, Tensor weight, float eps, Tensor out) const override {
    run(input, weight, eps, out);
  }

  void operator()(Tensor input, Tensor weight, Tensor out) const override {
    run_short(input, weight, out);
  }

  void run(const Tensor &input, const Tensor &weight, float eps, const Tensor &out) const {
    const auto dtype = out.dtype();
    if (!detail::ListContains(dtype, AllFloatTypes{})) {
      DispatchFunc<AllFloatTypes>(dtype, [](auto) {},
          "`Operator<RmsNorm, Device::Type::kCpu>::operator()`");
    }
    cpu::submit_rms_norm(input.data(), weight.data(), const_cast<void *>(out.data()), dtype, eps,
                         cpu::rms_norm_layout(batch_size_, nhead_, dim_, input_strides_, out_strides_));
  }

  void run_short(const Tensor &input, const Tensor &weight, const Tensor &out) const {
    run(input, weight, eps_, out);
  }
};
} // namespace

namespace compat {
template <>
INFINIOPS_INTERNAL void execute_native<RmsNorm, CpuRmsNorm, RmsNormOverload0, true>(
    const CpuRmsNorm &kernel, const RmsNormOverload0::Args &args) {
  kernel.run(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args));
}

template <>
INFINIOPS_INTERNAL void execute_native<RmsNorm, CpuRmsNorm, RmsNormOverload1, true>(
    const CpuRmsNorm &kernel, const RmsNormOverload1::Args &args) {
  kernel.run_short(std::get<0>(args), std::get<1>(args), std::get<2>(args));
}
} // namespace compat

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_rms_norm_0(Registry &registry) {
  static constexpr char id[] = "lm.native.cpu.rms_norm.0";
  using Routes = compat::fixed_import::PinnedOverloads<
      id, RmsNorm, CpuRmsNorm, device, 0, compat::RmsNormOverload0,
      compat::RmsNormOverload1>;
#if INFINIOPS_CPU_RMS_NORM_FUSED
  Routes::add(registry, compat::legacy_fused_object);
#elif defined(INFINIOPS_FIXED_CPU_NATIVE_ROUTES)
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops
