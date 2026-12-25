#include "../training_backend.h"
#include "../../../common/cuda_style/gate_training/gate_training.cuh"
#include "../../../common/cuda_style/gate_training/axis_transform.cuh"
#include "../../../common/cuda_style/gate_training/classify_clamp.cuh"

namespace {
struct metax_maca_gate_training final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_gate_training::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gate_training::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::axis_transform::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::classify_clamp::install_all<metax_training::Backend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gate_training)
