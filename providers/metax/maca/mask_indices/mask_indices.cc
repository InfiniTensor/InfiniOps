#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
struct metax_maca_mask_indices final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_mask_indices::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mask_indices)
