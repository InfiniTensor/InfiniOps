#include "cuda_aten.h"

namespace infini::ops::sdk {
namespace {
struct Slots {
  template <class Route> static constexpr std::size_t value = Route::fixed_nvidia_slot;
};
} // namespace

INFINIOPS_INTERNAL void register_infinitensor_nvidia_aten(Registry &registry) {
  compat::register_cuda_aten<Slots>(registry, Device::Type::kNvidia, "nvidia.torch_cuda");
}
} // namespace infini::ops::sdk
