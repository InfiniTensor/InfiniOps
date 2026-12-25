#include "../training_backend.h"
#include "../../../common/cuda_style/mask_predicates/kernel.cuh"

namespace {
struct metax_maca_mask_predicates final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_mask_predicates::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_predicates::add<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mask_predicates)
