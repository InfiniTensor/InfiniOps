#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
struct nvidia_cuda_mask_indices final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_mask_indices::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_mask_indices)
