#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
void register_layer_norm_training(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::layer_norm_training::add<hygon_training::Backend, 128>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_REGISTER_PACKAGE(register_layer_norm_training)
