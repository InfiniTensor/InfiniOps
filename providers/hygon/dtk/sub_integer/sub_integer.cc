#include "../training_backend.h"
#include "../../../common/cuda_style/sub_integer/kernel.cuh"

namespace {
struct hygon_dtk_sub_integer final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_sub_integer::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::sub_integer::add<hygon_training::Backend>(registry, "hygon.dtk.sub_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_sub_integer)
