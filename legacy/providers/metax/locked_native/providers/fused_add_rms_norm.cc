#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../../../providers/common/cuda_style/fused_add_rms_norm/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.fused_add_rms_norm.0";
using Backend = Runtime<device>;

class MetaXFusedAddRmsNorm final : public FusedAddRmsNorm
{

public:

  using FusedAddRmsNorm::FusedAddRmsNorm;

  void operator()(Tensor input, Tensor residual, const std::optional<Tensor> weight,
                  float) const override {
    cuda_style::submit_fused_add_rms_norm<Backend>(
        static_cast<Backend::Stream>(stream_), input.data(), residual.data(),
        weight ? weight->data() : nullptr, input.dtype(), input_strides_[input_strides_.size() - 2],
        residual_strides_[residual_strides_.size() - 2], num_tokens_, dim_, epsilon_);
  }
};

void register_fused_add_rms_norm(sdk::Registry &registry) {
  compat::add_overload<FusedAddRmsNorm, MetaXFusedAddRmsNorm, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
struct metax_pilot_fused_add_rms_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fused_add_rms_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_fused_add_rms_norm)
