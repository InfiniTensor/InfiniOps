#include <infini/ops/compat/generated.h>

#include "torch/ops/add/add.h"
#include "torch/tensor_.h"
#include "../../../../../providers/common/aten/add_execution.h"

namespace infini::ops {
template <Device::Type kDev>
Operator<Add, kDev, 1>::Operator(Tensor input, Tensor other, double alpha, Tensor out)
    : Add(input, other, alpha, out), device_index_(out.device().index()) {}

template <Device::Type kDev>
Operator<Add, kDev, 1>::Operator(Tensor input, Tensor other, Tensor out)
    : Operator(input, other, 1.0, out) {}

template <Device::Type kDev>
void Operator<Add, kDev, 1>::operator()(Tensor input, Tensor other,
                                       double alpha, Tensor out) const {
  auto at_input = ToAtenTensor<kDev>(const_cast<void *>(input.data()), input_shape_,
                                   input_strides_, input_type_, device_index_);
  auto at_other = ToAtenTensor<kDev>(const_cast<void *>(other.data()), other_shape_,
                                   other_strides_, other_type_, device_index_);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                 out_type_, device_index_);
  const auto at_alpha = at_input.is_floating_point()
                            ? at::Scalar(alpha)
                            : at::Scalar(static_cast<std::int64_t>(alpha));
  aten::add(at_out, at_input, at_other, at_alpha);
}

template class Operator<Add, Device::Type::kHygon, 1>;
#ifdef INFINIOPS_HYGON_FIXED_ATEN_PROFILE
template class Operator<Add, Device::Type::kCpu, 1>;
#endif
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

template <Device::Type device>
void register_slot(sdk::Registry &registry, const char *id) {
  using Frozen = Operator<Add, device, slot>;
  compat::add_overload<Add, Frozen, compat::AddOverload0>(
      registry, "Add", id, device, slot, compat::legacy_interface_only);
  compat::add_overload<Add, Frozen, compat::AddOverload1>(
      registry, "Add", id, device, slot, compat::legacy_interface_only);
}

void register_add(sdk::Registry &registry) {
  register_slot<Device::Type::kHygon>(registry, "hygon.aten.add");
#ifdef INFINIOPS_HYGON_FIXED_ATEN_PROFILE
  register_slot<Device::Type::kCpu>(registry, "cpu.aten.add");
#endif
}
} // namespace

struct hygon_aten_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_aten_add)
