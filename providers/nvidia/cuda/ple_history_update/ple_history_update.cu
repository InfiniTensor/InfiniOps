#include <infini/ops/contracts/ple_history_update.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::ple_history_update;
using Op = contracts::PleHistoryUpdate;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.init_indices.numel() > size_t(INT32_MAX)*256)
      return Support::No("PleHistoryUpdate exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    const size_t batch = a.init_indices.numel();
    if (!batch || !a.history.numel()) return;
    PleHistoryUpdateKernel<256><<<(batch+255)/256, 256, 0, stream>>>(
        out<int64_t>(a.history), in<int64_t>(a.ids), a.init_indices.data(), a.final_indices.data(),
        a.init_indices.dtype() == DataType::kInt64, batch, a.history.size(1), c.sequence, a.history.size(0));
  }
};

struct nvidia_cuda_ple_history_update final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_ple_history_update::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.ple_history_update");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_ple_history_update)
