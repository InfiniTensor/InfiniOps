#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/common/moe_device_guard.h"
#include "../../../providers/nvidia/cuda/moe_fused_gate/submission.h"

namespace infini::ops {
namespace {
class NvidiaFusedMoeGate final : public MoeFusedGate {
public:
  using MoeFusedGate::MoeFusedGate;

  static bool supports(Tensor weights, Tensor indices, Tensor input, Tensor bias,
                       std::size_t groups, std::size_t selected_groups, std::size_t shared,
                       float scale, bool apply_scale) {
    return MoeFusedGate::supports(weights, indices, input, bias, groups, selected_groups,
                                  shared, scale, apply_scale) &&
           nvidia_moe_gate::supports_groups(groups, input.size(1));
  }

  void operator()(Tensor weights, Tensor indices, Tensor input, Tensor bias,
                  std::size_t groups, std::size_t selected_groups, std::size_t shared,
                  float scale, bool apply_scale) const override {
    MoeDeviceGuard guard(metadata_[0].device().index());
    Invocation(weights, indices, input, bias, groups, selected_groups, shared, scale, apply_scale);
    if (!input.size(0))
      return;
    moe_detail::Require(nvidia_moe_gate::supports_groups(groups, input.size(1)));
    const nvidia_moe_gate::Geometry layout{input.size(0), input.size(1), weights.size(1), groups,
        selected_groups, shared, scale, apply_scale, input.dtype()};
    nvidia_moe_gate::submit(static_cast<cudaStream_t>(stream_), layout,
        input.data(), static_cast<const float *>(bias.data()), static_cast<float *>(weights.data()),
        static_cast<std::int32_t *>(indices.data()));
  }
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_moe_fused_gate_0, NvidiaFusedMoeGate)
