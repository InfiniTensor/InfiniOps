#include "../training_backend.h"
#include "../../../common/cuda_style/vocab_loss/compute.cuh"

namespace {
struct hygon_dtk_vocab_cross_entropy final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_vocab_cross_entropy::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::vocab_loss::install<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_vocab_cross_entropy)
