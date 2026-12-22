#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/fused_add_rms_norm/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaFusedAddRmsNorm final : public FusedAddRmsNorm {
public:

  using FusedAddRmsNorm::FusedAddRmsNorm;

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float) const override {
    cuda_style::submit_fused_add_rms_norm<Backend>(
        static_cast<Backend::Stream>(stream_), input.data(), residual.data(),
        weight ? weight->data() : nullptr, input.dtype(),
        input_strides_[input_strides_.size() - 2],
        residual_strides_[residual_strides_.size() - 2], num_tokens_, dim_, epsilon_);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_fused_add_rms_norm_0(Registry &registry) {
#if INFINIOPS_NVIDIA_FUSED_ADD_RMS_NORM_FUSED_GRAPH
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::add_overload<FusedAddRmsNorm, NvidiaFusedAddRmsNorm, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", "lm.native.nvidia.fused_add_rms_norm.0", device, 0,
      qualification);
}
} // namespace sdk
} // namespace infini::ops
