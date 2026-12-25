#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
struct nvidia_cuda_layer_norm_training final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_layer_norm_training::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::layer_norm_training::add<nvidia_training::Backend, 256>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_layer_norm_training)
