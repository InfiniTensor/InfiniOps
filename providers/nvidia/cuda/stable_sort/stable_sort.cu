#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
void register_stable_sort(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<nvidia_training::Backend>(registry, "nvidia.cuda.stable_sort");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_stable_sort, register_stable_sort)
