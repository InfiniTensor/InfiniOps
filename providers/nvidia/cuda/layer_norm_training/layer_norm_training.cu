#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
void register_layer_norm_training(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::layer_norm_training::add<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_layer_norm_training, register_layer_norm_training)
