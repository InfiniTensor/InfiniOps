#include <infini/ops/compat/generated.h>
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/runtime_utils.h"
#include "native/cuda/ops/copy/kernel.cuh"
#include "dispatcher.h"
#include "common/generic_utils.h"
#include "../../../providers/metax/native/copy/frozen_submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.copy.0";
class NativeCopy final : public Copy {
public:
  NativeCopy(Tensor input,bool non_blocking,Tensor out)
      : Copy(input,non_blocking,out),submission_(out,input_strides_,is_input_contiguous_) {}
  void operator()(Tensor input,bool,Tensor out) const override {
    submission_.run(static_cast<Runtime<device>::Stream>(stream_),input,out);
  }
private:
  metax::FrozenCopySubmission submission_;
};

void register_copy(sdk::Registry &registry) {
  compat::add_overload<Copy, NativeCopy, compat::CopyOverload0>(
      registry, "Copy", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
struct metax_pilot_copy final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_copy(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_copy)
