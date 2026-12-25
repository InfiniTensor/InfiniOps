#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
struct metax_maca_layer_norm_training final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_layer_norm_training::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::layer_norm_training::add<metax_training::Backend, 128>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_layer_norm_training)
