#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/convolution/kernel.h"

#include <stdexcept>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr char provider_id[] = "pilot.hygon.convolution.0";

class HygonConvolution final : public Convolution {
public:
  HygonConvolution(Tensor input, Tensor weight, std::optional<Tensor> bias,
                   std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                   std::vector<std::int64_t> dilation, bool transposed,
                   std::vector<std::int64_t> output_padding, std::int64_t groups, Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding,
                    groups, out) {
    // Keep the frozen base's normalized padding and empty Release descriptor.
    if (metadata_.spatial_ndim)
      kernel_ = hygon::prepare_convolution(
          {input, weight, bias, out},
          {metadata_.stride, metadata_.padding, metadata_.dilation, metadata_.groups});
  }

  std::size_t workspace_size_in_bytes() const override {
    return kernel_ ? kernel_->workspace_size_in_bytes() : 0;
  }

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<std::int64_t>, std::vector<std::int64_t>,
                  std::vector<std::int64_t>, bool, std::vector<std::int64_t>, std::int64_t,
                  Tensor out) const override {
    if (!kernel_ || !metadata_.output_size)
      return;
    kernel_->execute(execution_context(out.device()), {input, weight, bias, out}, {});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::Convolution>> kernel_;
};

void register_convolution(sdk::Registry &registry) {
  compat::add_overload<Convolution, HygonConvolution, compat::ConvolutionOverload0>(
      registry, "Convolution", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_convolution final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_convolution(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_convolution)
