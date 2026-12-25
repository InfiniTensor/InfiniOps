#include "../training_backend.h"
#include "../../../common/cuda_style/mul_integer/kernel.cuh"
#include "../common/active_stream.h"

namespace {
using namespace infini::ops;
struct Backend : nvidia_training::Backend {
  static bool current(const Context &ctx) { return nvidia::owns_stream(ctx); }
};

struct nvidia_cuda_mul_integer final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_mul_integer::publish(sdk::Registry &registry) {
  cuda_style::mul_integer::add<Backend>(registry, "nvidia.cuda.mul_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_mul_integer)
