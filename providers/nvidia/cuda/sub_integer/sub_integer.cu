#include "../training_backend.h"
#include "../../../common/cuda_style/sub_integer/kernel.cuh"

namespace {
void register_sub_integer(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::sub_integer::add<nvidia_training::Backend>(registry, "nvidia.cuda.sub_integer");
}
} // namespace
INFINIOPS_REGISTER_PACKAGE(register_sub_integer)
