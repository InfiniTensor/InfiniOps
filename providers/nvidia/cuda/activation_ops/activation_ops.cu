#include "../training_backend.h"
#include "../../../common/cuda_style/activation_ops/activation_ops.cuh"
#include "../../../common/cuda_style/activation_ops/axis_transform.cuh"
#include "../../../common/cuda_style/activation_ops/classify_clamp.cuh"

namespace {
struct nvidia_cuda_activation_ops final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_activation_ops::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::activation_ops::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
  cuda_style::axis_transform::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
  cuda_style::classify_clamp::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_activation_ops)
