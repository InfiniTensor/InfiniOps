#include <infini/ops/contracts/hc_combine_weighted_rms_norm.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::hc_combine_weighted_rms_norm;
using Op = contracts::HcCombineWeightedRmsNorm;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.injection_weight.numel() > INT32_MAX)
      return Support::No("HcCombineWeightedRmsNorm exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    const size_t groups = a.injection_weight.numel();
    if (!groups) return;
    const auto rows = groups / c.hc_count;
    dispatch(a.combined.dtype(), [&](auto tag) {
      using T = decltype(tag);
      if constexpr (sizeof(T) == 2) {
        auto tile = [&](auto threads, auto chunks) {
          constexpr int block = decltype(threads)::value, count = decltype(chunks)::value;
          if (c.hidden_size != block*4*count) return false;
          HcCombineWeightedRmsNormKernel<T, block, 4, count><<<groups, block, 0, stream>>>(
              out<T>(a.combined), out<T>(a.normed), in<T>(a.hyper_input), in<T>(a.block_output),
              in<T>(a.injection_weight), in<T>(a.weight), rows, c.hidden_size, c.hc_count, c.eps);
          return true;
        };
        auto aligned = [](const Tensor &t) { return reinterpret_cast<uintptr_t>(t.data()) % alignof(uint2) == 0; };
        if (aligned(a.hyper_input) && aligned(a.block_output) && aligned(a.weight) &&
            aligned(a.combined) && aligned(a.normed)) {
          using Single = std::integral_constant<int, 1>;
          using Double = std::integral_constant<int, 2>;
          using Wide = std::integral_constant<int, 512>;
          if (tile(Wide{}, Single{}) || tile(Wide{}, Double{}) ||
              tile(std::integral_constant<int, 256>{}, Single{})) return;
        }
      }
      HcCombineWeightedRmsNormScalarKernel<T, 256><<<groups, 256, 0, stream>>>(
          out<T>(a.combined), out<T>(a.normed), in<T>(a.hyper_input), in<T>(a.block_output),
          in<T>(a.injection_weight), in<T>(a.weight), rows, c.hidden_size, c.hc_count, c.eps);
    });
  }
};

struct nvidia_cuda_hc_combine_weighted_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_hc_combine_weighted_rms_norm::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.hc_combine_weighted_rms_norm");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_hc_combine_weighted_rms_norm)
