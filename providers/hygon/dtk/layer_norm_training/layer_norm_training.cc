#include "../training_backend.h"
#include "../../../common/cuda_style/layer_norm_training/kernel.cuh"

namespace {
struct hygon_dtk_layer_norm_training final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_layer_norm_training::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::layer_norm_training::add<hygon_training::Backend, 128>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_layer_norm_training)
