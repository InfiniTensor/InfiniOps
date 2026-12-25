#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
struct metax_maca_stable_sort final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_stable_sort::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<metax_training::Backend>(registry, "metax.maca.stable_sort");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_stable_sort)
