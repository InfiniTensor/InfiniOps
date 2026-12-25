#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/topk_softmax/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.topk_softmax.0";

class MetaXTopkSoftmax final : public TopkSoftmax {
public:
  using TopkSoftmax::TopkSoftmax;

  void operator()(Tensor input, std::optional<Tensor> bias, std::optional<Tensor> padding,
                  bool renormalize, Tensor weights, Tensor indices, Tensor token_indices) const override {
    ValidateCallMetadata(input, bias, padding, renormalize, weights, indices, token_indices);
    if (!launch_.tokens)
      return;
    metax::submit_topk_softmax(
        stream_, launch_,
        {input.data(), bias ? static_cast<const float *>(bias->data()) : nullptr,
         padding ? static_cast<const std::uint8_t *>(padding->data()) : nullptr,
         static_cast<float *>(weights.data()), indices.data(),
         static_cast<std::int32_t *>(token_indices.data())},
        "CudaTopkSoftmax::operator()");
  }

private:
  const metax::TopkSoftmaxLaunch launch_{num_tokens_, num_experts_, topk_, input_dtype_, index_dtype_,
                                        renormalize_, 0.0f, 0.0f};
};

void register_topk_softmax(sdk::Registry &registry) {
  compat::add_overload<TopkSoftmax, MetaXTopkSoftmax, compat::TopkSoftmaxOverload0>(
      registry, "TopkSoftmax", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_topk_softmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_topk_softmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_topk_softmax)
