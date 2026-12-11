#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

#include "cuda_activations.h"
#include "cuda_softmax.h"
#include "../../providers/metax/convolution.h"

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_infinitensor_metax_activations(Registry &registry) {
  constexpr auto device = Device::Type::kMetax;
  using Backend = Runtime<device>;
  using namespace compat;
  static constexpr char relu[] = "metax.maca.legacy_relu";
  static constexpr char gelu[] = "metax.maca.legacy_gelu";
  static constexpr char sigmoid[] = "metax.maca.legacy_sigmoid";
  static constexpr char silu[] = "metax.maca.legacy_silu";
  static constexpr char softmax[] = "metax.maca.legacy_softmax";
  static constexpr char convolution[] = "metax.maca.legacy_convolution";
  using fixed_import::PinnedOperator;
  using Routes = fixed_import::PinnedGroup<
      PinnedOperator<relu, Relu, LegacyCudaRelu<Backend>, device, 0>,
      PinnedOperator<gelu, Gelu, LegacyCudaGelu<Backend>, device, 0>,
      PinnedOperator<sigmoid, Sigmoid, LegacyCudaSigmoid<Backend>, device, 0>,
      PinnedOperator<silu, Silu, LegacyCudaSilu<Backend>, device, 0>,
      PinnedOperator<softmax, Softmax, LegacyCudaSoftmax<Backend>, device, 0>,
      PinnedOperator<convolution, Convolution, MetaXConvolution, device, 0>>;
  fixed_import::Assembly<Routes>::attach(registry);
}
} // namespace infini::ops::sdk
