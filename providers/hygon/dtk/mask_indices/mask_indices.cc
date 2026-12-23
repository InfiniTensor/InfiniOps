#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
void register_mask_indices(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_mask_indices, register_mask_indices)
