#include "../training_backend.h"
#include "../../../common/cuda_style/mask_indices/kernel.cuh"

namespace {
struct hygon_dtk_mask_indices final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_mask_indices::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_indices::add<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_mask_indices)
