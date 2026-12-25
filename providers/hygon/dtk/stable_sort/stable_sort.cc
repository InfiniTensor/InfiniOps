#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
struct hygon_dtk_stable_sort final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_stable_sort::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<hygon_training::Backend>(registry, "hygon.dtk.stable_sort");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_stable_sort)
