#include <infini/ops/compat/generated.h>
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/runtime_utils.h"
#include "native/cuda/ops/add/kernel.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "../../common/cuda_style/tensor_operators.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
using FrozenRms = compat::LegacyCudaRmsNorm<Runtime<device>>;
using NativeRms = FrozenRms;

void register_rms_norm(sdk::Registry &registry) {
  constexpr char id[] = "pilot.metax.rms_norm.0";
  compat::add_pinned_overload<RmsNorm, NativeRms, compat::RmsNormOverload0, false>(
      registry, "RmsNorm", id, device, 0);
  compat::add_pinned_overload<RmsNorm, NativeRms, compat::RmsNormOverload1, false>(
      registry, "RmsNorm", id, device, 0);
}
} // namespace

struct metax_pilot_rms_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rms_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_rms_norm)
