#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

namespace {
struct nvidia_cuda_gelu_backward final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_gelu_backward::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_gelu_backward)
