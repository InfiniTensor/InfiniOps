#include <infini/ops/compat/generated.h>

#include "../../../../../providers/ascend/aclnn/gemm/repeatable.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kAscend> : public Gemm {
public:
  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, trans_a, trans_b, y),
        submission_(a, b, y, trans_a_, trans_b_, batch_count_ > 1, alpha_) {}

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt, y) {}

  using Gemm::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float>, std::optional<float> beta,
                  std::optional<int>, std::optional<int>, Tensor y) const override {
    static_cast<void>(EffectiveBeta(c, beta));
    submission_.run(static_cast<aclrtStream>(stream_), const_cast<void *>(a.data()),
                    const_cast<void *>(b.data()), y.data());
  }

private:
  ascend::aclnn::RepeatableGemmSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.gemm.0";
using Native = Operator<Gemm, device>;

void register_gemm(sdk::Registry &registry) {
  compat::add_overload<Gemm, Native, compat::GemmOverload0>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Gemm, Native, compat::GemmOverload1>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_gemm)
