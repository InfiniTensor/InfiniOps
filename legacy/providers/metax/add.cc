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
using NativeAdd = compat::LegacyCudaAdd<Runtime<device>>;

void register_add(sdk::Registry &registry) {
  constexpr char id[] = "pilot.metax.add.0";
  compat::add_overload<Add, NativeAdd, compat::AddOverload0>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Add, NativeAdd, compat::AddOverload1>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_add)
