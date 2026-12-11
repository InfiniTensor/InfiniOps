#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/convolution/submission.h"

namespace infini::ops {
namespace {
class NvidiaConvolution final : public Convolution {
public:
  NvidiaConvolution(Tensor input, Tensor weight, std::optional<Tensor> bias,
                    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
                    const std::vector<std::int64_t> &dilation, bool transposed,
                    const std::vector<std::int64_t> &output_padding, std::int64_t groups, Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, out),
        submission_(input, weight, bias, out, metadata_.stride, metadata_.padding, metadata_.dilation, metadata_.groups) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias, std::vector<std::int64_t>,
                  std::vector<std::int64_t>, std::vector<std::int64_t>, bool,
                  std::vector<std::int64_t>, std::int64_t, Tensor out) const override {
    submission_.run(static_cast<cudaStream_t>(stream_), input.data(), weight.data(),
                    bias ? bias->data() : nullptr, out.data());
  }

private:
  nvidia_convolution::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_convolution_0(Registry &registry) {
  compat::add_overload<Convolution, NvidiaConvolution, compat::ConvolutionOverload0>(
      registry, "Convolution", "lm.native.nvidia.convolution.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
