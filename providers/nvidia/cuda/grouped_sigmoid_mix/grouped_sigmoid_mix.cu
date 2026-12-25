#include <infini/ops/contracts/grouped_sigmoid_mix.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::grouped_sigmoid_mix;
using Op = contracts::GroupedSigmoidMix;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (std::max(a.mixed_out.numel(), a.inject_out.numel()) > size_t(INT32_MAX)*256)
      return Support::No("GroupedSigmoidMix exceeds the supported CUDA layout or launch limits");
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
      GroupedSigmoidMixKernel<T, 256><<<(work + 255) / 256, 256, 0, stream>>>(
          out<T>(a.mixed_out), out<T>(a.inject_out), in<T>(a.up), in<T>(a.normed),
          in<T>(a.inject_logits), a.mixed_out.numel() / c.hidden_size, c.hidden_size, c.groups,
          a.inject_logits.ndim() > 1 ? a.inject_logits.stride(-2) : c.groups);
    });
  }
};

struct nvidia_cuda_grouped_sigmoid_mix final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_grouped_sigmoid_mix::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.grouped_sigmoid_mix");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_grouped_sigmoid_mix)
