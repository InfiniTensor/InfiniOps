#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/aten_add/submission.h"

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

template <Device::Type DeviceType> class AtenAdd final : public Add {
public:
  AtenAdd(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), ordinal_(out.device().index()) {}
  AtenAdd(Tensor input, Tensor other, Tensor out)
      : AtenAdd(input, other, 1.0, out) {}

  using Add::operator();

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    metax::submit_aten_add<DeviceType>(ordinal_, input.data(), {input_shape_, input_strides_, input_type_},
        other.data(), {other_shape_, other_strides_, other_type_}, alpha,
        out.data(), {out_shape_, out_strides_, out_type_});
  }

private:
  const int ordinal_;
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  using Native = AtenAdd<DeviceType>;
  compat::add_overload<Add, Native, compat::AddOverload0>(
      registry, "Add", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_overload<Add, Native, compat::AddOverload1>(
      registry, "Add", id, DeviceType, slot, compat::legacy_interface_only);
}

void register_add(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.add");
  add_route<Device::Type::kMetax>(registry, "metax.aten.add");
}
} // namespace

struct metax_linked_aten_alternate_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_aten_alternate_add)
