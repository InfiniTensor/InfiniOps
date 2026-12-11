#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/softmax/submission.h"

#include <cassert>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaSoftmax final : public Softmax {
public:
  NvidiaSoftmax(Tensor input, std::int64_t dim, std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out), submission_(input, checked_axis(input, out), out) {}
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, std::int64_t, std::optional<DataType>, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  std::size_t checked_axis([[maybe_unused]] const Tensor &input, [[maybe_unused]] const Tensor &out) const {
    assert(input_shape_ == out_shape_ && "`Softmax` input and output shapes must match");
    assert(dim_ >= 0 && dim_ < static_cast<std::int64_t>(ndim_) && "`Softmax` dim out of range");
    assert(!dtype_ || *dtype_ == out_type_);
    assert(input_type_ == out_type_ && "`Softmax` native provider requires matching input and output dtypes");
    assert(input.device() == out.device() && "`Softmax` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Softmax` output must not have broadcasted dimensions");
    return static_cast<std::size_t>(dim_);
  }

  cuda_style::SoftmaxSubmission<Backend> submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_softmax_0(Registry &registry) {
  compat::add_overload<Softmax, NvidiaSoftmax, compat::SoftmaxOverload0>(
      registry, "Softmax", "lm.native.nvidia.softmax.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
