#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../../../providers/common/cuda_style/softmax/submission.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.softmax.0";
using Backend = Runtime<device>;

class MetaXSoftmax final : public Softmax {
public:
  MetaXSoftmax(Tensor input, std::int64_t dim, std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out), submission_(input, checked_axis(input, out), out) {}

  void operator()(Tensor input, std::int64_t, std::optional<DataType>, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  std::size_t checked_axis([[maybe_unused]] const Tensor &input,
                           [[maybe_unused]] const Tensor &out) const {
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

void register_softmax(sdk::Registry &registry) {
  compat::add_overload<Softmax, MetaXSoftmax, compat::SoftmaxOverload0>(
      registry, "Softmax", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_softmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_softmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_softmax)
