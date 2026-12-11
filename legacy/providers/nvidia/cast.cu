#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/cast/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;

class NvidiaCast final : public Cast {
public:
  static bool supports(const Tensor &input, const Tensor &out) {
    return nvidia::cast_detail::supports(input, out);
  }

  NvidiaCast(const Tensor input, Tensor out)
      : Cast{checked(input, out), out}, device_(input.device()) {}

  void operator()(const Tensor input, Tensor out) const override {
    if (input.dtype() != input_dtype_ || out.dtype() != out_dtype_ ||
        input.shape() != input_shape_ || out.shape() != out_shape_ ||
        input.strides() != input_strides_ || out.strides() != out_strides_ ||
        input.device() != device_ || !supports(input, out))
      throw std::invalid_argument("NVIDIA Cast: call metadata or alias changed after Make");
    nvidia::cast_detail::submit(static_cast<cudaStream_t>(stream_), input, out, output_size_);
  }

private:
  static const Tensor &checked(const Tensor &input, const Tensor &out) {
    if (!supports(input, out))
      throw std::invalid_argument("NVIDIA Cast: unsupported dtype/device/layout or alias");
    return input;
  }

  Device device_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_cast_0(Registry &registry) {
  compat::add_overload<Cast, NvidiaCast, compat::CastOverload0>(
      registry, "Cast", "lm.native.nvidia.cast.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
