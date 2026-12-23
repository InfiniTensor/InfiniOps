#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/nvidia/cuda/plan_metadata.h"
#include "../../../providers/common/cuda_style/fill/submission.h"

#include <cassert>

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaFill final : public Fill {
public:
  NvidiaFill(const Tensor input, double value, Tensor out)
      : Fill{input, value, out}, submission_(out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor, double value, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), out, value);
  }

  void operator()(const Tensor, const Tensor, Tensor) const override {
    assert(false && "The CUDA `Fill` provider does not support Tensor values.");
  }

private:
  cuda_style::FillSubmission<Backend, false, nvidia::PlanMetadata> submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_fill_0, NvidiaFill)
