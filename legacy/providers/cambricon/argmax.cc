#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/argmax/execution.h"

namespace infini::ops {
template <>
class Operator<Argmax, Device::Type::kCambricon> : public Argmax {
public:
  static bool supports(const Tensor &input, std::optional<std::int64_t> dim,
                       bool keepdim, const Tensor &out) {
    return cambricon::argmax::supports(input, dim, keepdim, out);
  }

  Operator(const Tensor input, std::optional<std::int64_t> dim, bool keepdim,
           Tensor out)
      : Argmax(input, dim, keepdim, out) {}

  void operator()(const Tensor input, std::optional<std::int64_t> dim,
                  bool keepdim, Tensor out) const override {
    if (!supports(input, dim, keepdim, out) || input.shape() != input_shape_ ||
        input.strides() != input_strides_ || input.dtype() != input_type_ ||
        out.shape() != out_shape_ || out.strides() != out_strides_ ||
        out.dtype() != out_type_ || input.device().index() != device_index_ ||
        dim != dim_ || keepdim != keepdim_)
      throw std::invalid_argument("Cambricon Argmax prepared FP32 metadata changed");
    cambricon::argmax::execute(stream_, input, out);
  }
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
constexpr std::size_t slot = 0;
constexpr char provider_id[] = "pilot.cambricon.argmax.0";
using Native = Operator<Argmax, device, slot>;

void register_argmax(sdk::Registry &registry) {
  compat::add_overload<Argmax, Native, compat::ArgmaxOverload0>(
      registry, "Argmax", provider_id, device, slot, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_argmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_argmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_argmax)
