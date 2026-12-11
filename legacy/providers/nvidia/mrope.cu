#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/mrope/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaMrope final : public Mrope {
public:
  using Mrope::Mrope;

  void operator()(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor p,
                  int head, int rot, int st, int sh, int sw, bool interleaved,
                  Tensor qo, Tensor ko) const override {
    cuda_style::launch_mrope<Backend>(static_cast<Backend::Stream>(stream_),
        q, k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_mrope_0(Registry &registry) {
  compat::add_overload<Mrope, NvidiaMrope, compat::MropeOverload0>(
      registry, "Mrope", "lm.native.nvidia.mrope.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
