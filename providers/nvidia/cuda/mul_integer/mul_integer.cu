#include "../training_backend.h"
#include "../../../common/cuda_style/mul_integer/kernel.cuh"
#include "../common/active_stream.h"

namespace {
using namespace infini::ops;
struct Backend : nvidia_training::Backend {
  static bool current(const Context &ctx) { return nvidia::owns_stream(ctx); }
};

void register_mul_integer(sdk::Registry &registry) {
  cuda_style::mul_integer::add<Backend>(registry, "nvidia.cuda.mul_integer");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_mul_integer, register_mul_integer)
