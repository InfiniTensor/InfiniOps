#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/rms_norm/submission.h"

#include <cassert>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaRmsNorm final : public RmsNorm {
public:
  NvidiaRmsNorm(const Tensor &input, const Tensor &weight, float eps, const Tensor &out)
      : RmsNorm(input, weight, eps, out), submission_(input, out) {}

  NvidiaRmsNorm(const Tensor &input, const Tensor &weight, const Tensor &out)
      : NvidiaRmsNorm(input, weight, 1e-6F, out) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor weight, float eps, Tensor out) const override {
    run(input, weight, eps, out);
  }

  void operator()(Tensor input, Tensor weight, Tensor out) const override {
    run_short(input, weight, out);
  }

  void run(const Tensor &input, const Tensor &weight, float eps, const Tensor &out) const {
    if (!out.numel()) return;
    assert(input.dtype() == out.dtype());
    submission_.run(static_cast<Backend::Stream>(stream_), input, weight, eps, out);
  }

  void run_short(const Tensor &input, const Tensor &weight, const Tensor &out) const {
    run(input, weight, eps_, out);
  }

private:
  cuda_style::RmsNormSubmission<Backend> submission_;
};
} // namespace

namespace compat {
template <>
INFINIOPS_INTERNAL void execute_native<RmsNorm, NvidiaRmsNorm, RmsNormOverload0, true>(
    const NvidiaRmsNorm &kernel, const RmsNormOverload0::Args &args) {
  kernel.run(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args));
}

template <>
INFINIOPS_INTERNAL void execute_native<RmsNorm, NvidiaRmsNorm, RmsNormOverload1, true>(
    const NvidiaRmsNorm &kernel, const RmsNormOverload1::Args &args) {
  kernel.run_short(std::get<0>(args), std::get<1>(args), std::get<2>(args));
}
} // namespace compat

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_rms_norm_0(Registry &registry) {
  constexpr auto id = "lm.native.nvidia.rms_norm.0";
#if INFINIOPS_NVIDIA_RMS_NORM_FUSED
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::add_overload<RmsNorm, NvidiaRmsNorm, compat::RmsNormOverload0>(
      registry, "RmsNorm", id, device, 0, qualification);
  compat::add_overload<RmsNorm, NvidiaRmsNorm, compat::RmsNormOverload1>(
      registry, "RmsNorm", id, device, 0, qualification);
}
} // namespace sdk
} // namespace infini::ops
