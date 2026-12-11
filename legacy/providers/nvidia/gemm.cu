#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cublas/gemm/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;

class NvidiaGemm final : public Gemm {
public:
  template <typename... Tail>
  static bool supports(const Config &config, const Tensor a, const Tensor b,
                       const Tail &...tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto &y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }

  NvidiaGemm(const Tensor a, const Tensor b, const std::optional<Tensor> c,
             std::optional<float> alpha, std::optional<float> beta,
             std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Gemm{a, b, c, alpha, beta, trans_a, trans_b, y},
        submission_(a, b, y, trans_a_) {}

  NvidiaGemm(const Tensor a, const Tensor b, Tensor y)
      : NvidiaGemm{a, b, std::nullopt, std::nullopt, std::nullopt,
                   std::nullopt, std::nullopt, y} {}

  using Gemm::operator();

  bool capture_safe() const override { return true; }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    const auto handle = submission_.bind_stream(stream_);
    const auto effective_beta = EffectiveBeta(c, beta);
    const auto full = fp32_precision(a, b, y) == GemmConfig::Fp32Precision::FullFp32;
    submission_.submit(handle, a, b, y, alpha.value_or(alpha_), effective_beta,
                       trans_a.value_or(trans_a_), trans_b.value_or(trans_b_), full);
  }

private:
  nvidia::GemmSubmission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_gemm_0(Registry &registry) {
  constexpr auto id = "lm.native.nvidia.gemm.0";
#if INFINIOPS_NVIDIA_GEMM_FUSED_GRAPH
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::add_overload<Gemm, NvidiaGemm, compat::GemmOverload0>(
      registry, "Gemm", id, device, 0, qualification);
  compat::add_overload<Gemm, NvidiaGemm, compat::GemmOverload1>(
      registry, "Gemm", id, device, 0, qualification);
}
} // namespace sdk
} // namespace infini::ops
