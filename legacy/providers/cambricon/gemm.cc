#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/cnnl/gemm/submission.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kCambricon> : public Gemm {
public:
  Operator(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
           std::optional<float> beta, std::optional<int> trans_a, std::optional<int> trans_b,
           Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y), submission_(checked_a(a), b, y) {}

  Operator(Tensor a, Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, y) {}

  using Gemm::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int>, std::optional<int>, Tensor y) const override {
    submission_.execute(stream_, workspace_, workspace_size_in_bytes_, a, b, y,
                        alpha.value_or(alpha_), EffectiveBeta(c, beta));
  }

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

private:
  const Tensor &checked_a(const Tensor &a) const {
    assert(!trans_a_ && "`trans_a` is not currently supported");
    assert(!trans_b_ && "`trans_b` is not currently supported");
    return a;
  }

  cambricon::GemmSubmission<false, INFINIOPS_CAMBRICON_GEMM_CACHE_WORKSPACE != 0> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
constexpr char provider_id[] = "pilot.cambricon.gemm.0";
using Native = Operator<Gemm, device>;

void register_gemm(sdk::Registry &registry) {
  compat::add_overload<Gemm, Native, compat::GemmOverload0>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Gemm, Native, compat::GemmOverload1>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_gemm)
