#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/common/binary_geometry.h"
#include "../../../providers/cambricon/bang/mul/submission.h"
#include "native/cambricon/cnrt_utils.h"

namespace infini::ops {

template <>
class Operator<Mul, Device::Type::kCambricon> : public Mul {
public:
  Operator(const Tensor input, const Tensor other, Tensor out)
      : Mul(input, other, out),
        default_workspace_(cnrt_utils::AllocateDeviceBuffer(workspace_size_in_bytes())),
        submission_(input.device()) {}

  void operator()(const Tensor input, const Tensor other, Tensor out) const override {
    if (output_size_ == 0)
      return;
    const bool fast = cambricon::BinaryGeometry::linear(input.shape(), other.shape(), out.shape(),
        is_input_contiguous_, is_other_contiguous_, is_out_contiguous_);
    submission_.run(stream_, workspace_ ? workspace_ : default_workspace_.get(),
                    {out_shape_, out_strides_, input_strides_, other_strides_,
                     output_size_, fast, is_out_contiguous_},
                    out_type_, input.data(), other.data(), out.data());
  }

  std::size_t workspace_size_in_bytes() const override {
    return cambricon::MulSubmission::workspace_size_in_bytes(ndim_);
  }

private:
  cnrt_utils::DeviceBuffer default_workspace_;
  cambricon::MulSubmission submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_mul(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<Mul, device>;
  compat::add_overload<Mul, Native, compat::MulOverload0>(
      registry, "Mul", "pilot.cambricon.mul.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_mul)
