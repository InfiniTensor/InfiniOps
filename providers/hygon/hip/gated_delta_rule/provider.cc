#include <hip/hip_runtime_api.h>
#include "../../../common/cuda_style/gated_delta_rule/plan.h"
#include "gdr.h"
namespace infini::ops::hygon_delta {
namespace {
struct Backend {
  static constexpr auto device = Device::Type::kHygon;
  static constexpr auto launch = &submit;
  static bool current(const Context &ctx) {
    int index = -1;
    hipDevice_t owner = -1;
    return ctx.device.type() == device && ctx.stream &&
        hipGetDevice(&index) == hipSuccess && index >= 0 &&
        static_cast<std::size_t>(index) == ctx.device.index() &&
        hipStreamGetDevice(static_cast<hipStream_t>(ctx.stream), &owner) == hipSuccess && owner == index;
  }
  static Support supports_device(const Context &ctx) {
    if (!current(ctx)) return Support::No("gated delta requires its active device and owning stream");
    int width = 0;
    if (hipDeviceGetAttribute(&width, hipDeviceAttributeWarpSize, ctx.device.index()) != hipSuccess || width != 64)
      return Support::No("gated delta requires a verified 64-lane wave with 32-lane subgroups");
    return Support::Yes();
  }
};
struct hygon_hip_gated_delta final {
  static void publish(sdk::Registry &r);
};

void hygon_hip_gated_delta::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "hygon.hip.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "hygon.hip.gated_delta_rule_backward");
  r.set_default<gd::Forward>(Backend::device, "hygon.hip.gated_delta_rule");
  r.set_default<gd::Backward>(Backend::device, "hygon.hip.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::hygon_delta
using hygon_hip_gated_delta = infini::ops::hygon_delta::hygon_hip_gated_delta;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_hip_gated_delta)
