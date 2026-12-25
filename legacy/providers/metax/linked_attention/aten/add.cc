#include <infini/ops/compat/generated.h>

#include "stream.h"
#include "torch/ops/add/add.cc"

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

template <Device::Type DeviceType>
using FrozenAdd = Operator<Add, DeviceType, slot>;

template <Device::Type DeviceType>
class TypedAdd final : public FrozenAdd<DeviceType> {
public:
  using FrozenAdd<DeviceType>::FrozenAdd;

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    compat::run_aten_alternate_on_stream<DeviceType>(this->stream_, out.device().index(),
        [&] { FrozenAdd<DeviceType>::operator()(input, other, alpha, out); });
  }
};

struct Mapping : compat::AddCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &) {
    if (!rules::scalar_detail::floating_storage(args.out.dtype()))
      return Support::No("ATen Add typed route qualifies floating-point storage");
    return compat::alternate_aten_context(context);
  }
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  using Native = FrozenAdd<DeviceType>;
  compat::add_overload<Add, Native, compat::AddOverload0>(
      registry, "Add", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_overload<Add, Native, compat::AddOverload1>(
      registry, "Add", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_canonical_native_view<Add, TypedAdd<DeviceType>, Mapping>(
      registry, id, DeviceType, slot, compat::legacy_interface_only);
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
