#include <cuda_runtime_api.h>
#include "../../../common/cuda_style/gated_delta_rule/plan.h"

namespace infini::ops::cuda_delta {
namespace gd = cuda_style::gated_delta;
gd::Launch submit;
namespace {
struct Backend {
  static constexpr auto device = Device::Type::kNvidia;
  static constexpr auto launch = &submit;
  static bool current(const Context &ctx) {
    int index = -1;
    return ctx.device.type() == device &&
           cudaGetDevice(&index) == cudaSuccess && index == ctx.device.index();
  }
  static Support supports_device(const Context &ctx) {
    if (!current(ctx))
      return Support::No("gated delta needs the active NVIDIA device");
    return Support::Yes();
  }
};
struct nvidia_cuda_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void nvidia_cuda_gated_delta_rule::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "nvidia.cuda.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "nvidia.cuda.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::cuda_delta

using nvidia_cuda_gated_delta_rule = infini::ops::cuda_delta::nvidia_cuda_gated_delta_rule;
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_gated_delta_rule)
