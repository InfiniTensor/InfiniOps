#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/moe_topk/submission.h"

namespace infini::ops {
namespace {
class NvidiaTopkSoftmax final : public TopkSoftmax {
public:
  using TopkSoftmax::TopkSoftmax;

  NvidiaTopkSoftmax(const Config &config, Tensor input, std::optional<Tensor> bias,
                    std::optional<Tensor> padding, bool renormalize, Tensor weights,
                    Tensor indices, Tensor token_indices)
      : TopkSoftmax(input, bias, padding, renormalize, weights, indices, token_indices) {
    softcap_ = TopkSoftmaxConfig::SoftcapFrom(config);
    min_sum_ = TopkSoftmaxConfig::MinSumFrom(config);
  }

  static bool supports(const Config &, Tensor, std::optional<Tensor>,
                       std::optional<Tensor>, bool, Tensor, Tensor, Tensor) {
    return true;
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, std::optional<Tensor> bias, std::optional<Tensor> padding,
                  bool renormalize, Tensor weights, Tensor indices, Tensor token_indices) const override {
    ValidateCallMetadata(input, bias, padding, renormalize, weights, indices, token_indices);
    const nvidia_moe_topk::Geometry geometry{
        device_index_, static_cast<std::int32_t>(num_tokens_), static_cast<std::int32_t>(num_experts_),
        static_cast<std::int32_t>(topk_), input_dtype_, index_dtype_, renormalize_};
    nvidia_moe_topk::submit_softmax(static_cast<cudaStream_t>(stream_), geometry,
        nvidia_moe_topk::bind(input, bias, padding, weights, indices, token_indices), softcap_, min_sum_);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_topk_softmax_0(Registry &registry) {
  compat::add_overload<TopkSoftmax, NvidiaTopkSoftmax, compat::TopkSoftmaxOverload0>(
      registry, "TopkSoftmax", "lm.native.nvidia.topk_softmax.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
