#include <infini/ops/contracts/rms_norm_gate_mul.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::rms_norm_gate_mul;
using Op = contracts::RmsNormGateMul;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.input.size(0) > INT32_MAX)
      return Support::No("RmsNormGateMul exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.out.numel()) return;
    dispatch(a.input.dtype(), [&](auto tag) {
      using T = decltype(tag);
      dispatch(a.weight.dtype(), [&](auto w) {
        using W = decltype(w);
        auto reduce = [&](auto threads) {
          constexpr unsigned block = decltype(threads)::value;
          RmsNormGateMulKernel<block, T, W><<<a.input.size(0), block, 0, stream>>>(
              out<T>(a.out), in<T>(a.input), in<W>(a.weight), in<T>(a.gate),
              a.input.size(1), c.eps, c.sigmoid_gate, a.gate.stride(0), a.gate.stride(1),
              a.gate.size(1), a.weight.stride(0));
        };
        if (a.input.size(1) == 128) reduce(std::integral_constant<int, 128>{});
        else reduce(std::integral_constant<int, 256>{});
      });
    });
  }
};

struct nvidia_cuda_rms_norm_gate_mul final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_rms_norm_gate_mul::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.rms_norm_gate_mul");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rms_norm_gate_mul)
