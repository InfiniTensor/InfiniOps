#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rotary_embedding_infinilm/kernel.h"
#include "cuda_native.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

} // namespace

namespace sdk {
void register_metax_pilot_mul(Registry &);

INFINIOPS_INTERNAL void register_infinitensor_metax_native(Registry &registry) {
  register_metax_pilot_mul(registry);
  static constexpr char add[] = "metax.maca.legacy_add";
  static constexpr char rms_norm[] = "metax.maca.legacy_rms_norm";
  static constexpr char rope[] = "metax.maca.legacy_rope";
  using compat::fixed_import::PinnedOperator;
  using Routes = compat::fixed_import::PinnedGroup<
      PinnedOperator<add, Add, compat::LegacyCudaAdd<Backend>, device, 0>,
      PinnedOperator<rms_norm, RmsNorm, compat::LegacyCudaRmsNorm<Backend>, device, 0>,
      PinnedOperator<rope, RotaryEmbeddingInfinilm,
                     CudaRotaryEmbeddingInfinilm<Backend>, device, 0>>;
#ifdef INFINIOPS_FIXED_METAX_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops
