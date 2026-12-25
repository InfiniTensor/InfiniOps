#include <infini/ops/contracts/ple_paged_depthwise_conv1d.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::ple_paged_depthwise_conv1d;
using Op = contracts::PlePagedDepthwiseConv1d;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.input.size(0) > INT32_MAX || a.input.size(2) > size_t(UINT16_MAX)*256)
      return Support::No("PlePagedDepthwiseConv1d exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.input.numel()) return;
    const dim3 grid(a.input.size(0), (a.input.size(2)+255)/256);
    dispatch(a.input.dtype(), [&](auto tag) {
      using T = decltype(tag);
      auto run = [&](auto index) {
        using I = decltype(index);
        PlePagedDepthwiseConv1dKernel<T, I, 256><<<grid, 256, 0, stream>>>(
            out<T>(a.out), in<T>(a.input), in<T>(a.weight), out<T>(a.state),
            in<I>(a.init_indices), in<I>(a.final_indices), a.input.size(1), a.input.size(2),
            a.weight.size(2), c.dilation, a.state.size(0));
      };
      if (a.init_indices.dtype() == DataType::kInt32) run(int32_t{});
      else run(int64_t{});
    });
  }
};

struct nvidia_cuda_ple_paged_depthwise_conv1d final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_ple_paged_depthwise_conv1d::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.ple_paged_depthwise_conv1d");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_ple_paged_depthwise_conv1d)
