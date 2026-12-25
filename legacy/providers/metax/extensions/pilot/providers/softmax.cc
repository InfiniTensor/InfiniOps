#include "native/cuda/metax/ops/softmax/kernel.h"
#include <infini/ops/compat/generated.h>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.softmax.0";
using Native = Operator<Softmax, device>;

struct Mapping : compat::SoftmaxCanonicalMapping {
  static Support supports(const Context &, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    if (args.input.dtype() != args.out.dtype())
      return Support::No("legacy Softmax requires matching storage types");
    std::size_t axis = 0;
    if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
      return Support::No("MetaX Softmax axis is out of range");
    const auto width = args.input.size(axis);
    constexpr auto max_rows = std::size_t{65535} * 65535;
    if (width && args.out.numel() / width > max_rows)
      return Support::No("MetaX Softmax exceeds the row grid limit");
    return Support::Yes();
  }
};

struct metax_pilot_softmax final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_softmax::publish(sdk::Registry &registry) {
  compat::add_overload<Softmax, Native, compat::SoftmaxOverload0>(
      registry, "Softmax", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Softmax, Native, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_softmax)
