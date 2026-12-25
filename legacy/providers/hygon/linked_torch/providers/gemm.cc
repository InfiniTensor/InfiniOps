#include <infini/ops/compat/generated.h>

#include "torch/ops/gemm/gemm.h"
#include "torch/tensor_.h"
#include "../../../../../providers/common/aten/gemm_execution.h"

namespace infini::ops {
template <Device::Type kDev>
Operator<Gemm, kDev, 2>::Operator(Tensor a, Tensor b, std::optional<Tensor> c,
                                 std::optional<float> alpha, std::optional<float> beta,
                                 std::optional<int> trans_a, std::optional<int> trans_b,
                                 Tensor y)
    : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
      a_shape_(a.shape()), b_shape_(b.shape()), y_shape_(y.shape()),
      device_index_(y.device().index()) {}

template <Device::Type kDev>
Operator<Gemm, kDev, 2>::Operator(Tensor a, Tensor b, Tensor y)
    : Operator(a, b, std::nullopt, std::nullopt, std::nullopt,
               std::nullopt, std::nullopt, y) {}

template <Device::Type kDev>
void Operator<Gemm, kDev, 2>::operator()(Tensor a, Tensor b, std::optional<Tensor> c,
                                       std::optional<float> alpha, std::optional<float> beta,
                                       std::optional<int> trans_a, std::optional<int> trans_b,
                                       Tensor y) const {
  auto at_a = ToAtenTensor<kDev>(const_cast<void *>(a.data()), a_shape_,
                               a_strides_, a_type_, device_index_);
  auto at_b = ToAtenTensor<kDev>(const_cast<void *>(b.data()), b_shape_,
                               b_strides_, b_type_, device_index_);
  auto at_y = ToAtenTensor<kDev>(y.data(), y_shape_, y_strides_, y_type_, device_index_);
  const auto alpha_value = alpha.value_or(alpha_);
  const auto beta_value = EffectiveBeta(c, beta);
  constexpr bool fused = kDev == Device::Type::kCpu || kDev == Device::Type::kNvidia;
  aten::gemm<fused, true>(at_a, at_b, at_y, trans_a.value_or(trans_a_),
                          trans_b.value_or(trans_b_), alpha_value, beta_value);
}

template class Operator<Gemm, Device::Type::kHygon, 2>;
#ifdef INFINIOPS_HYGON_FIXED_ATEN_PROFILE
template class Operator<Gemm, Device::Type::kCpu, 2>;
#endif
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 2;

template <Device::Type device>
void register_slot(sdk::Registry &registry, const char *id) {
  using Frozen = Operator<Gemm, device, slot>;
  compat::add_overload<Gemm, Frozen, compat::GemmOverload0>(
      registry, "Gemm", id, device, slot, compat::legacy_interface_only);
  compat::add_overload<Gemm, Frozen, compat::GemmOverload1>(
      registry, "Gemm", id, device, slot, compat::legacy_interface_only);
}

void register_gemm(sdk::Registry &registry) {
  register_slot<Device::Type::kHygon>(registry, "hygon.aten.gemm");
#ifdef INFINIOPS_HYGON_FIXED_ATEN_PROFILE
  register_slot<Device::Type::kCpu>(registry, "cpu.aten.gemm");
#endif
}
} // namespace

struct hygon_aten_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_aten_gemm)
