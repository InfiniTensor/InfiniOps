#include "../training_backend.h"
#include "../../../common/cuda_style/gate_training/gate_training.cuh"
#include "../../../common/cuda_style/gate_training/axis_transform.cuh"
#include "../../../common/cuda_style/gate_training/classify_clamp.cuh"

namespace {
struct hygon_dtk_gate_training final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_gate_training::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gate_training::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::axis_transform::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::classify_clamp::install_all<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gate_training)
