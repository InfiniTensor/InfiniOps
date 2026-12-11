#include "../../convolution.h"

namespace {
using namespace infini::ops;

void register_convolution(sdk::Registry &registry) {
  compat::add_overload<Convolution, compat::MetaXConvolution, compat::ConvolutionOverload0>(
      registry, "Convolution", "pilot.metax.convolution.0", Device::Type::kMetax, 0,
      compat::legacy_interface_only);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(metax_pilot_convolution, register_convolution)
