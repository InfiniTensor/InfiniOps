#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
struct nvidia_cuda_stable_sort final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_stable_sort::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<nvidia_training::Backend>(registry, "nvidia.cuda.stable_sort");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_stable_sort)
