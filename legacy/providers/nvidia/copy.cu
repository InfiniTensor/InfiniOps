#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/copy/submission.h"
#include "../../../providers/nvidia/cuda/copy/shared_metadata.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;
using Metadata = nvidia::copy_metadata::DescriptorStorage<Backend,
    INFINIOPS_NVIDIA_COPY_SHARED_METADATA != 0>;

class NvidiaCopy final : public Copy {
public:
  NvidiaCopy(const Tensor input, bool non_blocking, Tensor out)
      : Copy{input, non_blocking, out}, owner_(nvidia::copy_metadata::Owner::for_device(input.device().index())),
        submission_(out, input_strides_, is_input_contiguous_) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, bool, Tensor out) const override {
    owner_.validate(static_cast<CUstream>(stream_));
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  const nvidia::copy_metadata::Owner owner_;
  cuda_style::CopySubmission<Backend, Metadata> submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_copy_0(Registry &registry) {
#if INFINIOPS_NVIDIA_COPY_FUSED_GRAPH
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::add_overload<Copy, NvidiaCopy, compat::CopyOverload0>(
      registry, "Copy", "lm.native.nvidia.copy.0", device, 0, qualification);
}
} // namespace sdk
} // namespace infini::ops
