#include "../training_backend.h"
#include "../../../common/cuda_style/gate_training/gate_training.cuh"
#include "../../../common/cuda_style/gate_training/axis_transform.cuh"
#include "../../../common/cuda_style/gate_training/classify_clamp.cuh"

namespace {
void register_gate_training(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gate_training::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
  cuda_style::axis_transform::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
  cuda_style::classify_clamp::install_all<nvidia_training::Backend>(registry, "nvidia.cuda");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_gate_training, register_gate_training)
