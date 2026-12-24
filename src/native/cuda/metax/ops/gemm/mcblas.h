#ifndef INFINI_OPS_METAX_GEMM_MCBLAS_H_
#define INFINI_OPS_METAX_GEMM_MCBLAS_H_

#include "native/cuda/metax/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMetax>
    : public BlasGemm<Blas<Device::Type::kMetax>> {
 public:
  using BlasGemm<Blas<Device::Type::kMetax>>::BlasGemm;

  bool capture_safe() const override { return true; }

  template <typename... Tail>
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const Tail&... tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto& y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }
};

}  // namespace infini::ops

#endif
