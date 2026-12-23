#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

namespace {
void register_gelu_backward(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_gelu_backward, register_gelu_backward)
