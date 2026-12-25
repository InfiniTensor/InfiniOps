#pragma once
#include <infini/ops/legacy.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/gemm_accumulate.h>

namespace infini::ops {
// The training API uses the destination as the addend. The LM overload
// with an optional, independent C tensor has different semantics.
class Gemm {
public:
  static void Call(const Handle &handle, const Config &cfg, Tensor a, Tensor b,
                   std::optional<float> alpha, std::optional<float> beta,
                   std::optional<int> trans_a, std::optional<int> trans_b, Tensor y) {
    const int ta = trans_a.value_or(0), tb = trans_b.value_or(0);
    if ((ta != 0 && ta != 1) || (tb != 0 && tb != 1) ||
        cfg.requires_config_aware_provider() ||
        (cfg.implementation_index() != 0 &&
         cfg.implementation_index() != Config::kAutomaticImplementation))
      throw std::invalid_argument("invalid training GEMM options");
    auto ctx = detail::context_from_handle(handle, y.device());
    if (y.dtype() != DataType::kFloat32 && beta.value_or(0) == 0) {
      functional::gemm(ctx, a, b, y, {alpha, ta, tb}, {"nvidia.cublas.gemm"});
      return;
    }
    functional::gemm_accumulate(ctx, a, b, y,
        {alpha.value_or(1), beta.value_or(0), ta != 0, tb != 0});
  }
};
} // namespace infini::ops
