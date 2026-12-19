#ifndef INFINI_OPS_ILUVATAR_GEMM_CUBLAS_H_
#define INFINI_OPS_ILUVATAR_GEMM_CUBLAS_H_

#include <cstdlib>
#include <string_view>
#include "native/cuda/iluvatar/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {
#ifdef ILUVATAR_DSV4_CUINFER
namespace ilu_gate {
constexpr int kSlices = 16;

// One CTA per output row. Each thread reads a column of the partial
// products, keeping adjacent columns coalesced on every iteration.
static __global__ void Fold(const float* parts, float* out, int rows) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float sum = parts[i];
#pragma unroll
  for (int j = 1; j < kSlices; ++j)
    sum += parts[i + j * rows * 256];
  out[i] = sum;
}
}  // namespace ilu_gate
#endif

template <>
class Operator<Gemm, Device::Type::kIluvatar>
    : public BlasGemm<Blas<Device::Type::kIluvatar>> {
 public:
  using Base = BlasGemm<Blas<Device::Type::kIluvatar>>;
  using Base::Base;
  using Base::operator();

  bool capture_safe() const override { return true; }

#ifdef ILUVATAR_DSV4_CUINFER
  size_t workspace_size_in_bytes() const override {
    return split_gate_ ? m_ * n_ * ilu_gate::kSlices * sizeof(float) : 0;
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    // Nested linear operators may not have their own scratch allocation.
    if (!split_gate_ || !workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes() ||
        c || trans_a.value_or(trans_a_) || trans_b.value_or(trans_b_) ||
        alpha.value_or(alpha_) != 1.f || beta.value_or(beta_) != 0.f) {
      Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
      return;
    }
    auto handle = GetHandle();
    auto stream = static_cast<cudaStream_t>(stream_);
    constexpr int part = 4096 / ilu_gate::kSlices;
    const float one = 1.f, zero = 0.f;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, n_, m_, part, &one,
            b.data(), CUDA_R_16BF, k_, part, a.data(), CUDA_R_16BF, k_, part,
            &zero, workspace_, CUDA_R_32F, n_, m_ * n_, ilu_gate::kSlices,
            CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("CoreX split-K gate projection failed");
    ilu_gate::Fold<<<m_, 256, 0, stream>>>(static_cast<const float*>(workspace_),
                                         static_cast<float*>(y.data()), m_);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("CoreX split-K gate reduction failed");
  }

 private:
  // The opt-in path changes FP32 reduction order. Only select it for
  // unscaled BF16 activations times a transposed BF16 gate, with FP32 output.
  bool use_split_gate() const {
    if (m_ == 0 || m_ > 64 || n_ != 256 || k_ != 4096 ||
        a_type_ != DataType::kBFloat16 || b_type_ != DataType::kBFloat16 ||
        y_type_ != DataType::kFloat32 || trans_a_ || trans_b_ ||
        a_strides_ != Tensor::Strides{4096, 1} ||
        b_strides_ != Tensor::Strides{1, 4096} ||
        y_strides_ != Tensor::Strides{256, 1}) return false;
    const char* option = std::getenv("INFINIOPS_DSV4_SPLIT_GATE");
    return option && std::string_view(option) == "1";
  }
  const bool split_gate_ = use_split_gate();
#endif
};

}  // namespace infini::ops

#endif
