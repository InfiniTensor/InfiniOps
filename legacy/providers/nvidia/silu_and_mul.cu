#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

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
  constexpr auto device = Device::Type::kNvidia;
  using Legacy = NvidiaSiluAndMul;
#ifdef INFINIOPS_LEGACY_NVIDIA_SILU_FUSED
  constexpr auto lifetime = compat::legacy_fused_object;
#else
  constexpr auto lifetime = compat::legacy_interface_only;
#endif
  compat::add_overload<SiluAndMul, Legacy, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "lm.native.nvidia.silu_and_mul.0", device, 0, lifetime);
}

} // namespace infini::ops::sdk
