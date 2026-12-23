#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
void register_stable_sort(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<metax_training::Backend>(registry, "metax.maca.stable_sort");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_stable_sort, register_stable_sort)
