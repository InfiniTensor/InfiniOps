#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/data_type_.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/silu_and_mul/submission.h"

namespace infini::ops {
namespace {
using Backend = Runtime<Device::Type::kNvidia>;

// Keep the legacy object's configuration, Handle and prepared-layout protocol;
// the provider component owns metadata storage, upload and device submission.
class NvidiaSiluAndMul final : public SiluAndMul {
public:
  NvidiaSiluAndMul(const Tensor input, Tensor out)
      : SiluAndMul(input, out), submission_(input, out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SiluAndMulSubmission<Backend> submission_;
};
} // namespace
} // namespace infini::ops

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_silu_and_mul_0(Registry &registry) {
#ifdef INFINIOPS_LEGACY_NVIDIA_SILU_FUSED
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::direct::nvidia_silu_and_mul_0<NvidiaSiluAndMul>::add(registry, qualification);
}
} // namespace infini::ops::sdk
