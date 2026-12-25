#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/gemm/submission.h"
#include "../../../../../providers/metax/maca/gemm/legacy_handle.h"

namespace {
using namespace infini::ops;

class MetaXGemm final : public Gemm {
public:
  MetaXGemm(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
            std::optional<float> beta, std::optional<int> transpose_a,
            std::optional<int> transpose_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, transpose_a, transpose_b, y),
        submission_(a, b, y, trans_a_) {}

  MetaXGemm(Tensor a, Tensor b, Tensor y)
      : MetaXGemm(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                  std::nullopt, y) {}

  using Gemm::operator();

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
                  std::optional<float> beta, std::optional<int> transpose_a,
                  std::optional<int> transpose_b, Tensor y) const override {
    const auto handle = metax::legacy_gemm_handle();
    submission_.bind_stream(handle, static_cast<mcStream_t>(stream_));
    const auto beta_value = EffectiveBeta(c, beta);
    submission_.run(handle, a, b, y, transpose_a.value_or(trans_a_),
                    transpose_b.value_or(trans_b_), alpha.value_or(alpha_), beta_value);
  }

private:
  metax::GemmSubmission submission_;
};

void register_gemm(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kMetax;
  constexpr char provider_id[] = "pilot.metax.gemm.0";
  compat::add_overload<Gemm, MetaXGemm, compat::GemmOverload0>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Gemm, MetaXGemm, compat::GemmOverload1>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_gemm)
