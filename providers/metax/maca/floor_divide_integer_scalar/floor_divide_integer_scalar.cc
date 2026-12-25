#include "../training_backend.h"
#include "../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh"

namespace {
struct metax_maca_floor_divide_integer_scalar final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_floor_divide_integer_scalar::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::floor_divide_integer_scalar::add<metax_training::Backend>(registry, "metax.maca.floor_divide_integer_scalar");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_floor_divide_integer_scalar)
