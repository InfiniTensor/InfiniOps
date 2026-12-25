#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/cnnl/softmax/submission.h"

namespace infini::ops {
template <>
class Operator<Softmax, Device::Type::kCambricon> : public Softmax {
public:
  Operator(const Tensor input, int64_t dim, std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out), submission_(input, checked_axis(input, out), out) {}

  void operator()(const Tensor input, int64_t dim, std::optional<DataType> dtype,
                  Tensor out) const override {
    assert((dim < 0 ? dim + static_cast<int64_t>(ndim_) : dim) == dim_ &&
           "CambriconSoftmax dim changed after descriptor creation");
    assert(dtype == dtype_ && "CambriconSoftmax dtype changed after descriptor creation");
    (void)dim;
    (void)dtype;
    submission_.execute(stream_, workspace_, workspace_size_in_bytes_, input, out);
  }

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

private:
  std::size_t checked_axis(const Tensor &input, const Tensor &out) const {
    assert(input_shape_ == out_shape_ && ndim_ && dim_ >= 0 && dim_ < static_cast<int64_t>(ndim_));
    assert(!dtype_ || *dtype_ == out_type_);
    assert(input_type_ == out_type_ && input.device() == out.device());
    assert(input_type_ == DataType::kFloat16 || input_type_ == DataType::kBFloat16 ||
           input_type_ == DataType::kFloat32);
    assert(!out.HasBroadcastDim());
    assert(std::all_of(input_strides_.begin(), input_strides_.end(), [](auto stride) { return stride >= 0; }));
    assert(std::all_of(out_strides_.begin(), out_strides_.end(), [](auto stride) { return stride >= 0; }));
    const auto axis = static_cast<std::size_t>(dim_);
    assert(!out.numel() || (cambricon::softmax_layout(input, axis) && cambricon::softmax_layout(out, axis)));
    (void)input;
    (void)out;
    return axis;
  }

  cambricon::SoftmaxSubmission<false> submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_softmax(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<Softmax, device>;
  compat::add_overload<Softmax, Native, compat::SoftmaxOverload0>(
      registry, "Softmax", "pilot.cambricon.softmax.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_softmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_softmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_softmax)
