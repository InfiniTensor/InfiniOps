#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

namespace {
struct metax_maca_gelu_backward final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_gelu_backward::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gelu_backward)
