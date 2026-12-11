#include <infini/ops/compat/generated.h>

#include "../../../../providers/ascend/aclnn/common/f43/backend.h"
#include "../../../../providers/ascend/aclnn/rms_norm/submission.h"

namespace infini::ops {
namespace {
class FrozenRmsNorm : public RmsNorm {
public:
  FrozenRmsNorm(const Tensor input, const Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out),
        submission_(input, weight, out, eps, validated_input_rows(input, out),
                    {std::move(out_shape_), std::move(out_strides_)}) {}

  void operator()(const Tensor input, const Tensor weight, float, Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, weight, out);
  }

private:
  ascend::aclnn::RmsRows validated_input_rows(const Tensor &input, const Tensor &out) {
    assert(ndim_ >= 2 && "`RmsNorm` Ascend path requires rank >= 2");
    assert(input.strides().back() == 1 && out.strides().back() == 1 &&
           "`RmsNorm` Ascend path requires a contiguous last dimension");
    return {std::move(input_shape_), std::move(input_strides_)};
  }

  ascend::aclnn::RmsNormSubmission<false, false, ascend::aclnn::FrozenTensorBackend, true> submission_;
};
} // namespace
namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_rms_norm(Registry &registry) {
  compat::add_overload<RmsNorm, FrozenRmsNorm, compat::RmsNormOverload0>(
      registry, "RmsNorm", "ascend.f43.rms_norm", Device::Type::kAscend, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
