#include <infini/ops/contracts/grouped_weighted_add.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::grouped_weighted_add;
using Op = contracts::GroupedWeightedAdd;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.out.numel() > size_t(INT32_MAX)*256)
      return Support::No("GroupedWeightedAdd exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.out.numel()) return;
    dispatch(a.out.dtype(), [&](auto tag) {
      using T = decltype(tag);
      GroupedWeightedAddKernel<T, 256><<<(a.out.numel() + 255) / 256, 256, 0, stream>>>(
          out<T>(a.out), in<T>(a.residual), in<T>(a.block_output), in<T>(a.injection_weight),
          a.block_output.numel() / c.hidden_size, c.hidden_size, c.groups);
    });
  }
};

struct nvidia_cuda_grouped_weighted_add final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_grouped_weighted_add::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.grouped_weighted_add");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_grouped_weighted_add)
