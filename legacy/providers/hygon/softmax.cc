#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/softmax/kernel.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr char provider_id[] = "pilot.hygon.softmax.0";

class HygonSoftmax final : public Softmax {
public:
  HygonSoftmax(Tensor input, std::int64_t dim, std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out),
        kernel_(hygon::prepare_softmax({input, out}, checked_axis(input, out))) {}

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }


  void operator()(Tensor input, std::int64_t, std::optional<DataType>, Tensor out) const override {
    kernel_->execute(execution_context(out.device()), {input, out}, {dim_});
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

  std::unique_ptr<sdk::Kernel<contracts::Softmax>> kernel_;
};

void register_softmax(sdk::Registry &registry) {
  compat::add_overload<Softmax, HygonSoftmax, compat::SoftmaxOverload0>(
      registry, "Softmax", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_softmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_softmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_softmax)
