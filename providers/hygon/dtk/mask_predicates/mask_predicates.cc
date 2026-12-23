#include "../training_backend.h"
#include "../../../common/cuda_style/mask_predicates/kernel.cuh"

namespace {
void register_mask_predicates(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::mask_predicates::add<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_mask_predicates, register_mask_predicates)
