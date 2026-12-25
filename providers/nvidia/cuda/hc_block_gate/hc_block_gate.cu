#include <infini/ops/contracts/hc_block_gate.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::hc_block_gate;
using Op = contracts::HcBlockGate;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (std::max(a.mixed_out.numel(), a.inject_out.numel()) > size_t(INT32_MAX)*256)
      return Support::No("HcBlockGate exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    const size_t work = std::max(a.mixed_out.numel(), a.inject_out.numel());
    if (!work) return;
    dispatch(a.up.dtype(), [&](auto tag) {
      using T = decltype(tag);
      HcBlockGateKernel<T, 256><<<(work + 255) / 256, 256, 0, stream>>>(
          out<T>(a.mixed_out), out<T>(a.inject_out), in<T>(a.up), in<T>(a.normed),
          in<T>(a.inject_logits), a.mixed_out.numel() / c.hidden_size, c.hidden_size, c.hc_count,
          a.inject_logits.ndim() > 1 ? a.inject_logits.stride(-2) : c.hc_count);
    });
  }
};

struct nvidia_cuda_hc_block_gate final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_hc_block_gate::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.hc_block_gate");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_hc_block_gate)
