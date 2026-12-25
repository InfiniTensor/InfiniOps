#include <infini/ops/contracts/grouped_rms_norm.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::grouped_rms_norm;
using Op = contracts::GroupedRmsNorm;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &c) {
    if (a.out.numel() / c.group_size > INT32_MAX)
      return Support::No("GroupedRmsNorm exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.out.numel()) return;
    const auto groups = a.out.numel() / c.group_size;
    dispatch(a.out.dtype(), [&](auto tag) {
      using T = decltype(tag);
      GroupedRmsNormKernel<T, 256><<<groups, 256, 0, stream>>>(
          out<T>(a.out), in<T>(a.input), in<T>(a.weight), a.out.numel(), a.out.size(-1),
          c.group_size, static_cast<float>(c.eps));
    });
  }
};

struct nvidia_cuda_grouped_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_grouped_rms_norm::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.grouped_rms_norm");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_grouped_rms_norm)
