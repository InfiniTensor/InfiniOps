#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/fill/submission.h"

#include <cassert>

namespace infini::ops {
template <> class Operator<Fill, Device::Type::kCambricon> : public Fill {
public:
  Operator(Tensor input, double value, Tensor out)
      : Fill(input, value, out),
        submission_(checked_output(input, out), out_shape_, out_strides_) {}

  Operator(Tensor input, Tensor value, Tensor out)
      : Fill(input, value, out),
        submission_(checked_output(input, value, out), out_shape_, out_strides_) {}

  void operator()(Tensor, double value, Tensor out) const override {
    submission_.run(stream_, workspace_, nullptr, value, out.data());
  }

  void operator()(Tensor, Tensor value, Tensor out) const override {
    submission_.run(stream_, workspace_, value.data(), 0.0, out.data());
  }

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

private:
  static const Tensor &checked_output(const Tensor &input, const Tensor &out) {
    assert(input.shape() == out.shape() &&
           "`CambriconFill` requires input and output to have the same shape.");
    assert(input.dtype() == out.dtype() &&
           "`CambriconFill` requires input and output to have the same dtype.");
    assert(input.device() == out.device() &&
           "`CambriconFill` requires input and output on the same device.");
    assert(!out.HasBroadcastDim() &&
           "`CambriconFill` output must not have broadcast dimensions.");
    (void)input;
    return out;
  }

  static const Tensor &checked_output(const Tensor &input, const Tensor &value,
                                      const Tensor &out) {
    assert(value.numel() == 1 && "`CambriconFill` requires a scalar Tensor value.");
    assert(value.dtype() == out.dtype() &&
           "`CambriconFill` requires Tensor value and output to have the same dtype.");
    assert(value.device() == out.device() &&
           "`CambriconFill` requires Tensor value and output on the same device.");
    (void)value;
    return checked_output(input, out);
  }

  cambricon::fill::Submission<false> submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_fill(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  constexpr char provider_id[] = "pilot.cambricon.fill.0";
  using Native = Operator<Fill, device>;
  compat::add_overload<Fill, Native, compat::FillOverload0>(
      registry, "Fill", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Fill, Native, compat::FillOverload1>(
      registry, "Fill", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_fill final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fill(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_fill)
