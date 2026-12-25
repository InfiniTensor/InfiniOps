#include "../training_backend.h"
#include "../../../common/cuda_style/vocab_loss/compute.cuh"

namespace {
struct metax_maca_vocab_cross_entropy final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_vocab_cross_entropy::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  using namespace cuda_style::vocab_loss;
#ifdef INFINIOPS_BUILDING_LIBRARY
  constexpr bool standalone = false; // package.json selects the product defaults
#else
  constexpr bool standalone = true;
#endif
  add<metax_training::Backend, Forward>(
      registry, std::string("metax.maca.vocab_cross_entropy:") + Forward::hash, standalone);
  add<metax_training::Backend, Backward>(
      registry, std::string("metax.maca.vocab_cross_entropy_backward:") + Backward::hash, standalone);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_vocab_cross_entropy)
