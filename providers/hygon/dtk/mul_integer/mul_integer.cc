#include "../training_backend.h"
#include "../../../common/cuda_style/mul_integer/kernel.cuh"

// DTK's CUDA frontend and the native HIP headers cannot be included together.
extern "C" int hipStreamGetDevice(void *stream, int *device);

namespace {
using namespace infini::ops;
struct Backend : hygon_training::Backend {
  static bool current(const Context &ctx) {
    int owner = -1;
    return hygon_training::Backend::current(ctx) &&
           hipStreamGetDevice(ctx.stream, &owner) == 0 && owner == ctx.device.index();
  }
};

struct hygon_dtk_mul_integer final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_mul_integer::publish(sdk::Registry &registry) {
  cuda_style::mul_integer::add<Backend>(registry, "hygon.dtk.mul_integer");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_mul_integer)
