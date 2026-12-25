#include <infini/ops/compat/generated.h>

#include "host_range_profiler.h"
#include "../../../providers/hygon/dtk/add/kernel.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

class HygonAdd final : public Add {
public:
  HygonAdd(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out),
        empty_(out.numel() == 0),
        kernel_(hygon::prepare_add({input, other, out}, input_strides_, other_strides_,
                                  is_input_contiguous_, is_other_contiguous_)) {}

  HygonAdd(Tensor input, Tensor other, Tensor out) : HygonAdd(input, other, 1.0, out) {}

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    if (empty_)
      return;
    [[maybe_unused]] HostRangeScope scope{HostRangeLayer::kBackendSubmit};
    kernel_->execute(execution_context(out.device()), {input, other, out}, {alpha});
  }

private:
  bool empty_;
  std::unique_ptr<sdk::Kernel<contracts::Add>> kernel_;
};

void register_add(sdk::Registry &registry) {
  constexpr char id[] = "pilot.hygon.add.0";
  compat::add_overload<Add, HygonAdd, compat::AddOverload0>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Add, HygonAdd, compat::AddOverload1>(
      registry, "Add", id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_add)
