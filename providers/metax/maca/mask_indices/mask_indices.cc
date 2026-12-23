#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
void register_mask_indices(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_mask_indices, register_mask_indices)
