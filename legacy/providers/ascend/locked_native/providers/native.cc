#include <infini/ops/compat/generated.h>

#include "../../../../../providers/ascend/aclnn/common/native_backend.h"
#include "../../../../../providers/ascend/aclnn/rms_norm/submission.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kAscend> : public RmsNorm {
#ifdef INFINIOPS_ASCEND_PILOT_COALESCE_RMS_ROWS
  static constexpr bool coalesce_rows = true;
#else
  static constexpr bool coalesce_rows = false;
#endif

public:
  Operator(const Tensor input, const Tensor weight, float eps, Tensor out)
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

  ascend::aclnn::RmsNormSubmission<false, coalesce_rows> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
using AscendRms = Operator<RmsNorm, Device::Type::kAscend, 0>;

void register_pilot(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kAscend;
  const compat::LegacyInterfaceOnly pinned;
  // Register only constructible original overloads. In particular, the pinned
  // Ascend class has no three-tensor constructor: do not invent short Make.
  compat::add_overload<RmsNorm, AscendRms, compat::RmsNormOverload0>(
      registry, "RmsNorm", "pilot.ascend.rms_norm.0", device, 0, pinned);
  compat::add_overload<RmsNorm, AscendRms, compat::RmsNormOverload1>(
      registry, "RmsNorm", "pilot.ascend.rms_norm.0", device, 0, pinned);
}
} // namespace

struct ascend_pilot final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_pilot(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, ascend_pilot)
