#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/aten_gemm/submission.h"

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 2;

template <Device::Type DeviceType> class AtenGemm final : public Gemm {
public:
  AtenGemm(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
            std::optional<float> beta, std::optional<int> trans_a,
            std::optional<int> trans_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
        a_shape_(a.shape()), b_shape_(b.shape()), y_shape_(y.shape()), ordinal_(y.device().index()) {}
  AtenGemm(Tensor a, Tensor b, Tensor y)
      : AtenGemm(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, y) {}

  using Gemm::operator();

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
                  std::optional<float> beta, std::optional<int> trans_a,
                  std::optional<int> trans_b, Tensor y) const override {
    const auto effective_beta = EffectiveBeta(c, beta);
    metax::submit_aten_gemm<DeviceType>(ordinal_,
        {a.data(), a_shape_, a_strides_, a_type_}, {b.data(), b_shape_, b_strides_, b_type_},
        {y.data(), y_shape_, y_strides_, y_type_}, alpha.value_or(alpha_), effective_beta,
        trans_a.value_or(trans_a_) != 0, trans_b.value_or(trans_b_) != 0);
  }

private:
  const Tensor::Shape a_shape_, b_shape_, y_shape_;
  const int ordinal_;
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  using Native = AtenGemm<DeviceType>;
  compat::add_overload<Gemm, Native, compat::GemmOverload0>(
      registry, "Gemm", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_overload<Gemm, Native, compat::GemmOverload1>(
      registry, "Gemm", id, DeviceType, slot, compat::legacy_interface_only);
}

void register_gemm(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.gemm");
  add_route<Device::Type::kMetax>(registry, "metax.aten.gemm");
}
} // namespace

struct metax_linked_aten_alternate_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_aten_alternate_gemm)
