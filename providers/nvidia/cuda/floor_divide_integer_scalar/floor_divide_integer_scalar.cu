#include "../training_backend.h"
#include "../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh"

namespace {
struct nvidia_cuda_floor_divide_integer_scalar final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void nvidia_cuda_floor_divide_integer_scalar::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::floor_divide_integer_scalar::add<nvidia_training::Backend>(registry, "nvidia.cuda.floor_divide_integer_scalar");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_floor_divide_integer_scalar)
