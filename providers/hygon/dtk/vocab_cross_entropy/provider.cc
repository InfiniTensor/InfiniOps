#include "../training_backend.h"
#include "../../../common/cuda_style/vocab_loss/compute.cuh"

namespace {
void register_loss(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::vocab_loss::install<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_vocab_cross_entropy, register_loss)
