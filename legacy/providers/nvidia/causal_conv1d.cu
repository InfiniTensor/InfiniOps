#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/causal_conv1d/submission.h"

#include <limits>

namespace infini::ops {
namespace {
class NvidiaCausalConv final : public CausalConv1d {
public:
  NvidiaCausalConv(Tensor input, Tensor weight, Tensor conv_state, std::optional<Tensor> bias,
                   std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state_indices,
                   std::optional<Tensor> final_state_indices, Tensor out,
                   std::optional<Tensor> final_conv_state)
      : CausalConv1d(input, weight, conv_state, bias, cu_seqlens, initial_state_indices,
                     final_state_indices, out, final_conv_state) {
    if (device_.type() != Device::Type::kNvidia)
      throw std::invalid_argument("causal conv requires NVIDIA");
    if (weight.size(2) != 4 || conv_state.size(2) != 3)
      throw std::invalid_argument("NVIDIA causal conv kernel requires K4 and state_len3");
    if (tokens_ > std::size_t(std::numeric_limits<std::int64_t>::max() - 3))
      throw std::overflow_error("NVIDIA causal conv history index exceeds int64");
    nvidia_causal_conv::check_device(device_.index());
    if (requests_ >= std::size_t(std::numeric_limits<int>::max()) || channels_ > 65535)
      throw std::invalid_argument("causal conv request/channel launch extent unsupported");
    nvidia_causal_conv::Views views{};
    for (std::size_t i = 0; i < metadata_.size(); ++i)
      views[i] = metadata_[i] ? &*metadata_[i] : nullptr;
    layout_ = nvidia_causal_conv::make_layout(views);
  }

  void operator()(Tensor input, Tensor weight, Tensor conv_state, std::optional<Tensor> bias,
                  std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state_indices,
                  std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    const Views views{input, weight, conv_state, bias, cu_seqlens, initial_state_indices,
                      final_state_indices, out, final_conv_state};
    nvidia_causal_conv::Buffers buffers{};
    for (std::size_t i = 0; i < views.size(); ++i) {
      const auto &tensor = views[i];
      if (tensor.has_value() != metadata_[i].has_value() ||
          (tensor && (!std::equal_to<Tensor>{}(*tensor, *metadata_[i]) ||
                      (tensor->numel() && !tensor->data()))))
        throw std::invalid_argument("causal conv metadata changed or nonempty storage is null");
      buffers[i] = tensor ? tensor->data() : nullptr;
    }
    nvidia_causal_conv::check_device(device_.index());
    nvidia_causal_conv::submit(static_cast<cudaStream_t>(stream_), dtype_, requests_, layout_, buffers);
  }

private:
  nvidia_causal_conv::Layout layout_{};
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_causal_conv1d_0(Registry &registry) {
  compat::add_overload<CausalConv1d, NvidiaCausalConv, compat::CausalConv1dOverload0>(
      registry, "CausalConv1d", "lm.native.nvidia.causal_conv1d.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
