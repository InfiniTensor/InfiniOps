#include <infini/ops/contracts/grouped_dot_rms_gate.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::grouped_dot_rms_gate;
using Op = contracts::GroupedDotRmsGate;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.hidden.size(0) > INT32_MAX || a.hidden.size(1)/a.value.size(1) > UINT16_MAX)
      return Support::No("GroupedDotRmsGate exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.hidden.numel()) return;
    const auto width = a.value.size(1);
    const dim3 grid(a.hidden.size(0), a.hidden.size(1)/width);
    dispatch<true>(a.hidden.dtype(), [&](auto tag) {
      using T = decltype(tag);
      GroupedDotRmsGateKernel<T, 256><<<grid, 256, 0, stream>>>(
          in<T>(a.key), in<T>(a.value), in<T>(a.hidden), in<T>(a.norm_key_w), in<T>(a.norm_query_w),
          in<T>(a.norm_conv_w), c.eps, out<T>(a.gated), out<T>(a.normed), width, a.hidden.size(1),
          a.key.stride(0), a.value.stride(0));
    });
  }
};

struct nvidia_cuda_grouped_dot_rms_gate final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_grouped_dot_rms_gate::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.grouped_dot_rms_gate");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_grouped_dot_rms_gate)
