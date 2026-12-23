#include "../../common/direct_registration.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/silu/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaSilu final : public Silu {
public:
  NvidiaSilu(Tensor input, Tensor out) : Silu(input, out), submission_(input, out) {}
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SiluSubmission<Backend> submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_silu_0, NvidiaSilu)
