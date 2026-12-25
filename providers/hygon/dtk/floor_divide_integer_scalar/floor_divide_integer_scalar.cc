#include "../training_backend.h"
#include "../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh"

namespace {
struct hygon_dtk_floor_divide_integer_scalar final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_floor_divide_integer_scalar::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::floor_divide_integer_scalar::add<hygon_training::Backend>(registry, "hygon.dtk.floor_divide_integer_scalar");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_floor_divide_integer_scalar)
