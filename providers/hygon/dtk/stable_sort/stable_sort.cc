#include "../training_backend.h"
#include "../../../common/cuda_style/stable_sort/kernel.cuh"

namespace {
void register_stable_sort(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::stable_sort::add<hygon_training::Backend>(registry, "hygon.dtk.stable_sort");
}
} // namespace
INFINIOPS_REGISTER_PACKAGE(register_stable_sort)
