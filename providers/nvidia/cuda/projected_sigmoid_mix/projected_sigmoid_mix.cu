#include <infini/ops/contracts/projected_sigmoid_mix.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::projected_sigmoid_mix;
using Op = contracts::ProjectedSigmoidMix;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &c) {
    if (c.groups > 8 || a.down.size(-1) % 8 || a.mixed_out.numel() > size_t(INT32_MAX)*8)
      return Support::No("ProjectedSigmoidMix exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.mixed_out.numel()) return;
    const size_t count = a.mixed_out.numel() / c.hidden_size;
    dispatch<true>(a.down.dtype(), [&](auto tag) {
      using T = decltype(tag);
      auto run = [&](auto alignment) {
        constexpr int warps = 8;
        const auto grid = (a.mixed_out.numel() + warps - 1) / warps;
        ProjectedSigmoidMixKernel<T, warps, decltype(alignment)::value><<<grid, warps*32, 0, stream>>>(
            out<T>(a.mixed_out), out<T>(a.inject_out), in<T>(a.down), in<T>(a.weight),
            in<T>(a.normed), in<T>(a.inject_logits), count, c.hidden_size, c.groups,
            a.down.size(-1), a.down.stride(-2), a.inject_logits.stride(-2));
      };
      if (Aligned16(a.down.data()) && Aligned16(a.weight.data()) &&
          (count == 1 || a.down.stride(-2) % 8 == 0)) run(std::true_type{});
      else run(std::false_type{});
    });
  }
};

struct nvidia_cuda_projected_sigmoid_mix final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_projected_sigmoid_mix::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.projected_sigmoid_mix");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_projected_sigmoid_mix)
