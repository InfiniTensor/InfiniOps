#ifndef INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_
#define INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_

#include "native/cuda/nvidia/blas.h"
#include "native/cuda/nvidia/ops/gemm/handle_owner.h"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gemm/blas.h"
#include "native/cuda/ops/gemm/kernel.cuh"

namespace infini::ops::small_rows {

template <int M>
inline void launch(const Tensor& a, const Tensor& b, Tensor& y,
                   Runtime<Device::Type::kNvidia>::Stream stream) {
  using B = __nv_bfloat16;
  int n = y.size(1);
  auto x = reinterpret_cast<const B*>(a.data()),
       w = reinterpret_cast<const B*>(b.data());
  auto out = reinterpret_cast<B*>(y.data());
  if (a.size(1) == 8192) {
    constexpr int threads = M == 2 ? 512 : 256;
    gemv<B, M, 8192, threads><<<n, threads, 0, stream>>>(x, w, out, n);
  } else
    gemv<B, M, 2048, 256><<<n, 256, 0, stream>>>(x, w, out, n);
}
}  // namespace infini::ops::small_rows

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kNvidia, 0>
    : public BlasGemm<Blas<Device::Type::kNvidia>> {
 public:
  template <typename... Tail>
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const Tail&... tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto& y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }

  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : BlasGemm<Blas<Device::Type::kNvidia>>{a,    b,       c,       alpha,
                                              beta, trans_a, trans_b, y},
        handle_{NvidiaGemmHandle::Acquire(
            y.device().index(),
            static_cast<cublasMath_t>(
                CUBLAS_DEFAULT_MATH |
                CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION))} {}

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  using Base = BlasGemm<Blas<Device::Type::kNvidia>>;

  using Base::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    // Small BF16 projections with physically contiguous weight rows only.
    // Keep batched, strided, scaled and transposed calls on cuBLAS.
    if (a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
        (m_ == 1 || m_ == 2) &&
        ((k_ == 8192 && n_ >= 128 && n_ <= 512) ||
         (k_ == 2048 && (n_ == 1 || (n_ >= 128 && n_ <= 8192)))) &&
        !c && !trans_a.value_or(trans_a_) && !trans_b.value_or(trans_b_) &&
        alpha.value_or(alpha_) == 1.f && beta.value_or(0.f) == 0.f &&
        a.dtype() == DataType::kBFloat16 && a.dtype() == b.dtype() &&
        y.dtype() == a.dtype() && a.IsContiguous() && y.IsContiguous() &&
        b.stride(0) == 1 && b.stride(1) == k_ && Aligned16(a.data()) &&
        Aligned16(b.data())) {
      auto stream =
          static_cast<Runtime<Device::Type::kNvidia>::Stream>(stream_);
      if (m_ == 1)
        small_rows::launch<1>(a, b, y, stream);
      else
        small_rows::launch<2>(a, b, y, stream);
      return;
    }
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }

  bool capture_safe() const override { return true; }

 protected:
  cublasHandle_t GetHandle() const override { return handle_->get(); }

 private:
  std::shared_ptr<NvidiaGemmHandle> handle_;
};

}  // namespace infini::ops

#endif
