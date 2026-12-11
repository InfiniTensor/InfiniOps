#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/take/submission.h"

namespace infini::ops {
namespace {
class NvidiaTake final : public Take {
public:
  static bool supports(Tensor input, Tensor index, Tensor out) {
    return nvidia_take::Submission::supports(input, index, out, false);
  }

  NvidiaTake(Tensor input, Tensor index, Tensor out)
      : Take(input, index, out) {
    nvidia_take::Submission::validate(input, index, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor index, Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || index.shape() != index_shape_ ||
        index.strides() != index_strides_ || index.dtype() != index_type_ ||
        out.shape() != out_shape_ || out.strides() != out_strides_ ||
        out.dtype() != out_type_ || out.device().index() != device_index_)
      throw std::invalid_argument("NVIDIA Take call metadata changed after Make");
    nvidia_take::Submission::run(static_cast<cudaStream_t>(stream_), input, index, out);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_take_0(Registry &registry) {
  compat::add_overload<Take, NvidiaTake, compat::TakeOverload0>(
      registry, "Take", "lm.native.nvidia.take.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
