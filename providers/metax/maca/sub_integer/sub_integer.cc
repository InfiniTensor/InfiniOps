#include "../training_backend.h"
#include "../../../common/cuda_style/sub_integer/kernel.cuh"

namespace {
struct metax_maca_sub_integer final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_sub_integer::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::sub_integer::add<metax_training::Backend>(registry, "metax.maca.sub_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_sub_integer)
