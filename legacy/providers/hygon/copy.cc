#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/copy/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr char provider_id[] = "pilot.hygon.copy.0";

class HygonCopy final : public Copy {
public:
  HygonCopy(const Tensor input, bool non_blocking, Tensor out)
      : Copy{input, non_blocking, out}, submission_(out, input_strides_, is_input_contiguous_) {}

  void operator()(const Tensor input, bool, Tensor out) const override {
    submission_.run(static_cast<hygon::CopyRuntime::Stream>(stream_), input, out);
  }

private:
  hygon::CopySubmission submission_;
};

void register_copy(sdk::Registry &registry) {
  compat::add_overload<Copy, HygonCopy, compat::CopyOverload0>(
      registry, "Copy", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
struct hygon_pilot_copy final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_copy(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_copy)
