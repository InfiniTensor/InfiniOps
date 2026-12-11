#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/separate_table_rope/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuSeparateTableRope final : public SeparateTableRope {
 public:
  using SeparateTableRope::SeparateTableRope;

  static bool supports(Tensor x, Tensor positions, Tensor sine, Tensor cosine, bool neox, Tensor y) {
    return x.device().type() == device && SeparateTableRope::supports(x, positions, sine, cosine, neox, y);
  }

  void operator()(Tensor x, Tensor positions, Tensor sine, Tensor cosine, bool neox, Tensor y) const override {
    if (!x.numel())
      return;
    if (!detail::ListContains(x.dtype(), AllFloatTypes{}))
      DispatchFunc<AllFloatTypes>(x.dtype(), [](auto) {}, "SeparateTableRope CPU data");
    if (!detail::ListContains(positions.dtype(), AllIntTypes{}))
      DispatchFunc<AllIntTypes>(positions.dtype(), [](auto) {}, "SeparateTableRope CPU positions");
    cpu::submit_separate_table_rope(x, positions, sine, cosine, neox, y);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_separate_table_rope_0(Registry &registry) {
  compat::add_overload<SeparateTableRope, CpuSeparateTableRope, compat::SeparateTableRopeOverload0>(
      registry, "SeparateTableRope", "lm.native.cpu.separate_table_rope.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
