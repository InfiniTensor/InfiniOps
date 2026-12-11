#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/moe_topk/submission.h"

namespace infini::ops {
namespace {
class NvidiaTopkSigmoid final : public TopkSigmoid {
public:
  using TopkSigmoid::TopkSigmoid;

  void operator()(Tensor input, std::optional<Tensor> bias, std::optional<Tensor> padding,
                  bool renormalize, double routed_scale, Tensor weights,
                  Tensor indices, Tensor token_indices) const override {
    ValidateCallMetadata(input, bias, padding, renormalize, routed_scale, weights, indices, token_indices);
    const nvidia_moe_topk::Geometry geometry{
        device_index_, static_cast<std::int32_t>(num_tokens_), static_cast<std::int32_t>(num_experts_),
        static_cast<std::int32_t>(topk_), input_dtype_, index_dtype_, renormalize_};
    nvidia_moe_topk::submit_sigmoid(static_cast<cudaStream_t>(stream_), geometry,
        nvidia_moe_topk::bind(input, bias, padding, weights, indices, token_indices),
        static_cast<float>(routed_scaling_factor_));
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_topk_sigmoid_0(Registry &registry) {
  compat::add_overload<TopkSigmoid, NvidiaTopkSigmoid, compat::TopkSigmoidOverload0>(
      registry, "TopkSigmoid", "lm.native.nvidia.topk_sigmoid.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
