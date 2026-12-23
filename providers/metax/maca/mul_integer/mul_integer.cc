#include "../training_backend.h"
#include "../../../common/cuda_style/mul_integer/kernel.cuh"

namespace {
using namespace infini::ops;
using Backend = metax_training::Backend;

void register_mul_integer(sdk::Registry &registry) {
  cuda_style::mul_integer::add<Backend>(registry, "metax.maca.mul_integer");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_mul_integer, register_mul_integer)
