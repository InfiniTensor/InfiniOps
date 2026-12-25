#include "../../convolution.h"

namespace {
using namespace infini::ops;

void register_convolution(sdk::Registry &registry) {
  compat::add_overload<Convolution, compat::MetaXConvolution, compat::ConvolutionOverload0>(
      registry, "Convolution", "pilot.metax.convolution.0", Device::Type::kMetax, 0,
      compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_convolution final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_convolution(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_convolution)
