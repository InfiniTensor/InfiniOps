#include "../training_backend.h"
#include "../../../common/cuda_style/activation_ops/activation_ops.cuh"
#include "../../../common/cuda_style/activation_ops/axis_transform.cuh"
#include "../../../common/cuda_style/activation_ops/classify_clamp.cuh"

namespace {
struct metax_maca_activation_ops final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_activation_ops::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::activation_ops::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::axis_transform::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::classify_clamp::install_all<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_activation_ops)
