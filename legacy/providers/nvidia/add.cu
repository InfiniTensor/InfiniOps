#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "host_range_profiler.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "binary_metadata.h"
#include "../../../providers/common/cuda_style/add/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaAdd final : public Add {
public:
  NvidiaAdd(const Tensor input, const Tensor other, double alpha, Tensor out)
      : Add{input, other, alpha, out},
        submission_(out, input_strides_, other_strides_, is_input_contiguous_,
                    is_other_contiguous_) {}

  NvidiaAdd(const Tensor input, const Tensor other, Tensor out)
      : NvidiaAdd(input, other, 1.0, out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other, double alpha,
                  Tensor out) const override {
    run(input, other, alpha, out);
  }

  void run(const Tensor &input, const Tensor &other, double alpha, const Tensor &out) const {
    if (submission_.empty())
      return;
    [[maybe_unused]] HostRangeScope backend_submit{HostRangeLayer::kBackendSubmit};
    submission_.run(static_cast<Backend::Stream>(stream_), input.data(), other.data(),
                    const_cast<void *>(out.data()), alpha);
  }

private:
  cuda_style::AddSubmission<Backend, nvidia::LegacyBinaryMetadata> submission_;
};
} // namespace

namespace compat {
template <>
INFINIOPS_INTERNAL void execute_native<Add, NvidiaAdd, AddOverload0, true>(
    const NvidiaAdd &kernel, const AddOverload0::Args &args) {
  kernel.run(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args));
}
} // namespace compat

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_add_0(Registry &registry) {
  constexpr auto id = "lm.native.nvidia.add.0";
  compat::add_overload<Add, NvidiaAdd, compat::AddOverload0>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Add, NvidiaAdd, compat::AddOverload1>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
