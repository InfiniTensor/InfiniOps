#include "../../common/direct_registration.h"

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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_separate_table_rope_0, NvidiaSeparateTableRope)
