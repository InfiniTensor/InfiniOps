#include <infini/ops/compat/generated.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rotary_embedding_infinilm/kernel.h"

#include "cuda_native.h"
#include "../../providers/nvidia/binary_metadata.h"
#include "cuda_activations.h"
#include "cuda_softmax.h"
#include "../../../providers/nvidia/cuda/plan_metadata.h"
#include "../../providers/nvidia/convolution.h"
#include "../../../providers/common/cuda_style/mul/submission.h"

namespace infini::ops::sdk {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaMul final : public Mul {
public:
  NvidiaMul(Tensor input, Tensor other, Tensor out)
      : Mul(input, other, out),
        submission_(out, input_strides_, other_strides_,
                    is_input_contiguous_, is_other_contiguous_) {}

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input.data(),
                    other.data(), out.data());
  }

private:
  cuda_style::MulSubmission<Backend, nvidia::LegacyBinaryMetadata> submission_;
};
} // namespace

INFINIOPS_INTERNAL void register_infinitensor_nvidia_native(Registry &registry) {
  using namespace compat;
  Binding<Add>::add<LegacyCudaAdd<Backend, cuda_style::AddSubmission<Backend, nvidia::LegacyBinaryMetadata>>>(
      registry, "nvidia.cuda.legacy_add", device, 0, legacy_interface_only);
  Binding<Mul>::add<NvidiaMul>(
      registry, "nvidia.cuda.legacy_mul", device, 0, legacy_interface_only);
  Binding<Relu>::add<LegacyCudaRelu<Backend, cuda_style::ReluSubmission<Backend, nvidia::PlanMetadata>>>(
      registry, "nvidia.cuda.legacy_relu", device, 0, legacy_interface_only);
  Binding<Gelu>::add<LegacyCudaGelu<Backend>>(
      registry, "nvidia.cuda.legacy_gelu", device, 0, legacy_interface_only);
  Binding<Sigmoid>::add<LegacyCudaSigmoid<Backend>>(
      registry, "nvidia.cuda.legacy_sigmoid", device, 0, legacy_interface_only);
  Binding<Silu>::add<LegacyCudaSilu<Backend>>(
      registry, "nvidia.cuda.legacy_silu", device, 0, legacy_interface_only);
  Binding<Softmax>::add<LegacyCudaSoftmax<Backend, cuda_style::SoftmaxSubmission<Backend, nvidia::PlanMetadata>>>(
      registry, "nvidia.cuda.legacy_softmax", device, 0, legacy_interface_only);
  Binding<Convolution>::add<NvidiaConvolution>(
      registry, "nvidia.cuda.legacy_convolution", device, 0, legacy_interface_only);
  Binding<RmsNorm>::add<LegacyCudaRmsNorm<Backend>>(
      registry, "nvidia.cuda.legacy_rms_norm", device, 0, legacy_interface_only);
  Binding<RotaryEmbeddingInfinilm>::add<CudaRotaryEmbeddingInfinilm<Backend>>(
      registry, "nvidia.cuda.legacy_rope", device, 0, legacy_interface_only);
}
} // namespace infini::ops::sdk
