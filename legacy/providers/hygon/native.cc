#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/gemm/submission.h"
#include "../../../providers/hygon/dtk/gemm/handle_policy.h"

namespace {
using namespace infini::ops;

struct LegacyBlas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kBlasSuccess = CUBLAS_STATUS_SUCCESS;
  static constexpr auto BlasCreate = cublasCreate;
  static constexpr auto BlasDestroy = cublasDestroy;
};

class HygonGemm final : public Gemm {
public:
  HygonGemm(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
            std::optional<float> beta, std::optional<int> transpose_a,
            std::optional<int> transpose_b, Tensor y)
      : Gemm(a, b, c, alpha, beta, transpose_a, transpose_b, y),
        submission_(a, b, y, trans_a_) {}

  HygonGemm(Tensor a, Tensor b, Tensor y)
      : HygonGemm(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                  std::nullopt, y) {}

  using Gemm::operator();

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
                  std::optional<float> beta, std::optional<int> transpose_a,
                  std::optional<int> transpose_b, Tensor y) const override {
    const auto handle = hygon::FrozenGemmHandle<LegacyBlas>::get();
    submission_.bind_stream(handle, static_cast<cudaStream_t>(stream_));
    const auto beta_value = EffectiveBeta(c, beta);
    submission_.run(handle, a, b, y, transpose_a.value_or(trans_a_),
                    transpose_b.value_or(trans_b_), alpha.value_or(alpha_), beta_value);
  }

private:
  hygon::GemmSubmission submission_;
};

void register_pilot(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kHygon;
#ifdef INFINIOPS_HYGON_LM_PRIMITIVES
  compat::add_overload<Gemm, HygonGemm, compat::GemmOverload0>(
      registry, "Gemm", "pilot.hygon.gemm.0", device, 0,
      compat::legacy_interface_only);
  compat::add_overload<Gemm, HygonGemm, compat::GemmOverload1>(
      registry, "Gemm", "pilot.hygon.gemm.0", device, 0,
      compat::legacy_interface_only);
#else
  compat::Binding<Gemm>::add<HygonGemm>(
      registry, "pilot.hygon.gemm.0", device, 0, compat::legacy_interface_only);
#endif
}
} // namespace
struct hygon_pilot_native final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_pilot(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_native)
