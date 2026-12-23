#include "../../common/direct_registration.h"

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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(cpu_separate_table_rope_0, CpuSeparateTableRope)
