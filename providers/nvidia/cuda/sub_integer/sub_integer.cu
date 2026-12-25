#include "../training_backend.h"
#include "../../../common/cuda_style/sub_integer/kernel.cuh"

namespace {
struct nvidia_cuda_sub_integer final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_sub_integer::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::sub_integer::add<nvidia_training::Backend>(registry, "nvidia.cuda.sub_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_sub_integer)
