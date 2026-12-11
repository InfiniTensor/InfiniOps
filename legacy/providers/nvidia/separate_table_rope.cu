#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/separate_table_rope/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaSeparateTableRope final : public SeparateTableRope {
public:
  using SeparateTableRope::SeparateTableRope;

  static bool supports(Tensor input, Tensor positions, Tensor sin, Tensor cos,
                       bool neox, Tensor out) {
    return SeparateTableRope::supports(input, positions, sin, cos, neox, out) &&
           separate_rope_nvidia::layout_supported(input, positions, sin, cos, neox, out);
  }

  void operator()(Tensor input, Tensor positions, Tensor sin, Tensor cos,
                  bool neox, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, positions, sin, cos, neox, out);
  }

private:
  cuda_style::SeparateTableRopeSubmission<Backend> submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_separate_table_rope_0(Registry &registry) {
  compat::add_overload<SeparateTableRope, NvidiaSeparateTableRope, compat::SeparateTableRopeOverload0>(
      registry, "SeparateTableRope", "lm.native.nvidia.separate_table_rope.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
