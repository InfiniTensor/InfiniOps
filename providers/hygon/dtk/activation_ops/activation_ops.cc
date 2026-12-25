#include "../training_backend.h"
#include "../../../common/cuda_style/activation_ops/activation_ops.cuh"
#include "../../../common/cuda_style/activation_ops/axis_transform.cuh"
#include "../../../common/cuda_style/activation_ops/classify_clamp.cuh"

namespace {
struct hygon_dtk_activation_ops final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_activation_ops::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::activation_ops::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::axis_transform::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::classify_clamp::install_all<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_activation_ops)
