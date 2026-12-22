#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/fused_add_rms_norm/submission.h"

#ifdef INFINIOPS_LEGACY_TUNING
#include "profile.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>
#endif

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaFusedAddRmsNorm final : public FusedAddRmsNorm
#ifdef INFINIOPS_LEGACY_TUNING
    , public compat::SelectableAdapter
#endif
{
#ifdef INFINIOPS_LEGACY_TUNING
  compat::ProjectedPlan<contracts::FusedAddRmsNorm> alternative_;
#endif

public:
#ifdef INFINIOPS_LEGACY_TUNING
  template <class Tuple>
  void prepare_alternative(const Context &ctx, const Tuple &args, compat::Preparation purpose) {
    alternative_.bind(ctx, {std::get<0>(args), std::get<1>(args), std::get<2>(args)},
                      {epsilon_}, purpose, capture_safe());
  }
  void disable_alternative() { alternative_.disable(); }
#endif

  using FusedAddRmsNorm::FusedAddRmsNorm;

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float) const override {
#ifdef INFINIOPS_LEGACY_TUNING
    if (alternative_) {
      Context ctx(input.device());
      ctx.stream = stream_;
      if (alternative_.run(ctx, {input, residual, weight}, {epsilon_}))
        return;
    }
#endif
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
