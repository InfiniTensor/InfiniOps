#include "../../../../../common/copy/rt_zero.h"

// DTK can expose a HIP stream without a CUDA driver context. This
// submission retains no native graph handles. Verify the actual owner.
extern "C" int hipStreamGetDevice(void *, int *);
namespace {
infini::ops::Support dtk_stream(const infini::ops::Context &ctx) {
  using namespace infini::ops;
  namespace rt = infini::rt::runtime;
  int current = -1, owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      infini::rt::runtime_device_type() != ctx.device.type() ||
      rt::GetDevice(&current) != rt::kSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)
    return Support::No("DTK zero fill needs an active matching HIP stream");
  return Support::Yes();
}
using DtkZeroFill = RuntimeZeroFill<dtk_stream>;
} // namespace
INFINIOPS_IMPLEMENTATION(CANDIDATE, DtkZeroFill)
