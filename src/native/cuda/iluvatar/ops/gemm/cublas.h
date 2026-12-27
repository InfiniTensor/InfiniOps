#ifndef INFINI_OPS_ILUVATAR_GEMM_CUBLAS_H_
#define INFINI_OPS_ILUVATAR_GEMM_CUBLAS_H_

#include "native/cuda/iluvatar/blas.h"
#include "native/cuda/ops/gemm/blas.h"

#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
#include "native/cuda/iluvatar/ops/gemm/gemv.cuh"
#endif

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kIluvatar>
    : public BlasGemm<Blas<Device::Type::kIluvatar>> {
 public:
  using Base = BlasGemm<Blas<Device::Type::kIluvatar>>;
  using Base::Base;
  using Base::operator();

  bool capture_safe() const override { return true; }

#if defined(__IXCC__) && __IVCORE_ARCH_LIST__ == 11
  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    const float scale = alpha.value_or(alpha_);
    // Preserve BLAS behavior for zero alpha, C/beta and transpose requests.
    if (m_ == 1 && !c && beta.value_or(beta_) == 0.0f && scale != 0.0f &&
        !trans_a.value_or(trans_a_) && !trans_b.value_or(trans_b_) &&
        iluvatar_bf16_gemv::CanLaunch(a, b, y)) {
      using namespace iluvatar_bf16_gemv;
      const auto stream = static_cast<cudaStream_t>(stream_);
      if (a.size(1) % 64 == 0) {
        Launch<1, kProjectionThreads>(a, b, y, scale, stream);
      } else {
        Launch<kOutputs, kThreads>(a, b, y, scale, stream);
      }
      if (const auto error = cudaGetLastError(); error != cudaSuccess) {
        throw std::runtime_error(std::string("launching Iluvatar GEMV: ") +
                                 cudaGetErrorString(error));
      }
      return;
    }
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }
#endif
};

}  // namespace infini::ops

#endif
