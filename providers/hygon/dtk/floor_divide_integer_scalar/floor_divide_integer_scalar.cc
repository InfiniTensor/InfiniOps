#include "../training_backend.h"
#include "../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh"

namespace {
void register_floor_divide_integer_scalar(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::floor_divide_integer_scalar::add<hygon_training::Backend>(registry, "hygon.dtk.floor_divide_integer_scalar");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_floor_divide_integer_scalar, register_floor_divide_integer_scalar)
