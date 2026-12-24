#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
void register_mask_indices(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_REGISTER_PACKAGE(register_mask_indices)
