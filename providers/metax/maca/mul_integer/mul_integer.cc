#include "../training_backend.h"
#include "../../../common/cuda_style/mul_integer/kernel.cuh"

namespace {
using namespace infini::ops;
using Backend = metax_training::Backend;

struct metax_maca_mul_integer final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mul_integer::publish(sdk::Registry &registry) {
  cuda_style::mul_integer::add<Backend>(registry, "metax.maca.mul_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mul_integer)
