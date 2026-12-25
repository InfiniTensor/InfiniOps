#include <infini/ops/contracts/moe_append_shared_route.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::moe_append_shared_route;
using Op = contracts::MoeAppendSharedRoute;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.topk_weights.size(0) > INT32_MAX)
      return Support::No("MoeAppendSharedRoute exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.out_ids.numel()) return;
    dispatch(a.shared_weight.dtype(), [&](auto tag) {
      using T = decltype(tag);
      MoeAppendSharedRouteKernel<T><<<a.topk_weights.size(0), 32, 0, stream>>>(
          in<float>(a.topk_weights), a.topk_ids.data(), a.topk_ids.dtype() == DataType::kInt64,
          in<T>(a.shared_weight), out<float>(a.out_weights), out<void>(a.out_ids),
          a.topk_weights.size(1), c.shared_expert);
    });
  }
};

struct nvidia_cuda_moe_append_shared_route final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_moe_append_shared_route::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.moe_append_shared_route");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_moe_append_shared_route)
