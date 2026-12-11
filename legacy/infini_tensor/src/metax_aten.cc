#include "cuda_aten.h"

namespace infini::ops::sdk {
namespace {
struct Slots {
  template <class Route> static constexpr std::size_t value = Route::fixed_metax_slot;
};
struct Prefix {
  inline static constexpr std::string_view value = "metax.torch_cuda";
};
using Routes = compat::FixedCudaAtenRoutes<Slots, Prefix, Device::Type::kMetax>;
} // namespace

INFINIOPS_INTERNAL void register_infinitensor_metax_aten(Registry &registry) {
  compat::fixed_import::Assembly<Routes>::attach(registry);
}
} // namespace infini::ops::sdk
