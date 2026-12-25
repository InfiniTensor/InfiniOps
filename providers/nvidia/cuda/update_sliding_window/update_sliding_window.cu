#include <infini/ops/contracts/update_sliding_window.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::update_sliding_window;
using Op = contracts::UpdateSlidingWindow;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.init_indices.numel() > size_t(INT32_MAX)*256)
      return Support::No("UpdateSlidingWindow exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    const size_t batch = a.init_indices.numel();
    if (!batch || !a.history.numel()) return;
    UpdateSlidingWindowKernel<256><<<(batch+255)/256, 256, 0, stream>>>(
        out<int64_t>(a.history), in<int64_t>(a.ids), a.init_indices.data(), a.final_indices.data(),
        a.init_indices.dtype() == DataType::kInt64, batch, a.history.size(1), c.sequence, a.history.size(0));
  }
};

struct nvidia_cuda_update_sliding_window final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_update_sliding_window::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.update_sliding_window");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_update_sliding_window)
