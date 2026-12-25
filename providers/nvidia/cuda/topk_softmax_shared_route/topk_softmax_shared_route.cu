#include <infini/ops/contracts/topk_softmax_shared_route.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::topk_softmax_shared_route;
using Op = contracts::TopkSoftmaxSharedRoute;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.topk_weights.size(1) > 17 || a.gating_output.size(1) > 256)
      return Support::No("TopkSoftmaxSharedRoute exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.gating_output.numel()) return;
    dispatch(a.gating_output.dtype(), [&](auto tag) {
      using T = decltype(tag);
      TopkSoftmaxWarpKernel<T, int32_t><<<a.gating_output.size(0), 32, 0, stream>>>(
          in<T>(a.gating_output), nullptr, a.is_padding ? in<uint8_t>(*a.is_padding) : nullptr,
          out<float>(a.topk_weights), out<int32_t>(a.topk_indices), out<int32_t>(a.token_expert_indices),
          a.gating_output.size(0), a.gating_output.size(1), a.topk_weights.size(1)-1, c.renormalize,
          c.softcap, c.min_sum, a.shared_logits.data(), a.shared_logits.stride(0),
          c.shared_expert, a.topk_weights.size(1));
    });
  }
};

struct nvidia_cuda_topk_softmax_shared_route final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_topk_softmax_shared_route::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.topk_softmax_shared_route");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_topk_softmax_shared_route)
