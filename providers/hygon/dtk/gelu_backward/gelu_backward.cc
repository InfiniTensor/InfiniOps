#include "../training_backend.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

namespace {
struct hygon_dtk_gelu_backward final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_gelu_backward::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gelu_backward)
