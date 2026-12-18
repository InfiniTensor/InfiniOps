#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef ILUVATAR_DSV4_CUINFER
#include "native/cuda/iluvatar/v4_dense.cuh"
#include "native/cuda/iluvatar/v4_split_k.cuh"
#endif
#include "base/i8_gemm.h"
#include "native/cuda/iluvatar/caster.cuh"
namespace infini::ops {
namespace ilu_i8 {
template <class T>
static __global__ void scale(const int* dots, const float* a, const float* b,
                             T* out, size_t n, size_t cols) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    out[i] = Caster<Device::Type::kIluvatar>::template Cast<T>(
        float(dots[i]) * (a[i / cols] * b[i % cols]));
  }
}
}  // namespace ilu_i8
template <>
class Operator<I8Gemm, Device::Type::kIluvatar> : public I8Gemm {
 public:
  static bool supports(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
                       const std::optional<Tensor> bias) {
    if (a.ndim() != 2 || b.ndim() != 2 || c.ndim() != 2 || a.size(1) == 0 ||
        a.size(1) > INT32_MAX / (128 * 128) || b.size(0) != a.size(1) ||
        a.dtype() != DataType::kInt8 || b.dtype() != DataType::kInt8 ||
        as.dtype() != DataType::kFloat32 || bs.dtype() != DataType::kFloat32 ||
        (c.dtype() != DataType::kFloat32 && c.dtype() != DataType::kBFloat16 &&
         c.dtype() != DataType::kFloat16) ||
        c.shape() != Tensor::Shape{a.size(0), b.size(1)} ||
        as.shape() != Tensor::Shape{a.size(0), 1} ||
        bs.shape() != Tensor::Shape{b.size(1), 1} || !a.IsContiguous() ||
        !c.IsContiguous() || !as.IsContiguous() || !bs.IsContiguous() ||
        (!b.IsContiguous() &&
         (b.stride(0) != 1 ||
          b.stride(1) != static_cast<ptrdiff_t>(b.size(0)))) ||
        c.device().type() != Device::Type::kIluvatar ||
        a.device() != c.device() || b.device() != c.device() ||
        as.device() != c.device() || bs.device() != c.device())
      return false;

    return !bias && c.numel() <= SIZE_MAX / sizeof(int) &&
           c.size(0) <= INT_MAX && c.size(1) <= INT_MAX;
  }
  Operator(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
           std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias), bytes_(sizeof(int) * c.numel()) {
#ifdef ILUVATAR_DSV4_CUINFER
    if (supports(c, a, as, b, bs, bias) && c.dtype() == DataType::kBFloat16 &&
        c.numel() && c.size(1) % 128 == 0 && a.size(1) % 128 == 0) {
      if (auto bytes = split_.prepare(c.size(0), c.size(1), a.size(1),
                                      !b.IsContiguous())) {
        bytes_ = bytes;
        return;
      }
      bytes_ = std::max<size_t>(
          v4_dense::Bytes(c.size(0), c.size(1), a.size(1), !b.IsContiguous()),
          256);
      v4_dense::CheckStatus(cuinferCreate(&dense_));
      return;
    }
#endif
    if (!supports(c, a, as, b, bs, bias) ||
        cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Unsupported I8 GEMM or unavailable CoreX BLAS");
  }
  ~Operator() override {
#ifdef ILUVATAR_DSV4_CUINFER
    if (dense_) cuinferDestroy(dense_);
#endif
    if (handle_) cublasDestroy(handle_);
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }
  void operator()(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
                  std::optional<Tensor> bias) const override {
    if (!c.numel()) return;
    if (!supports(c, a, as, b, bs, bias) || !workspace_ ||
        workspace_size_in_bytes_ < bytes_ ||
        dynamic_cast<const DeepseekV4JoinedQkvConfig*>(config_ptr_.get()))
      throw std::invalid_argument("Unsupported I8 GEMM layout");
    auto stream = static_cast<cudaStream_t>(stream_);
    const int one = 1, zero = 0;
    const int m = c.size(0), n = c.size(1), k = a.size(1);
#ifdef ILUVATAR_DSV4_CUINFER
    if (split_) {
      split_.run(stream, m, n, b.data(), bs.data(), a.data(), as.data(),
                 c.data(), workspace_);
      return;
    }
    if (dense_) {
      v4_dense::Run(dense_, stream, m, n, k, b.data(), bs.data(), a.data(),
                    as.data(), c.data(), workspace_, !b.IsContiguous());
      return;
    }
#endif
    if (cublasSetStream(handle_, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasGemmEx(handle_, b.IsContiguous() ? CUBLAS_OP_N : CUBLAS_OP_T,
                     CUBLAS_OP_N, n, m, k, &one, b.data(), CUDA_R_8I,
                     b.IsContiguous() ? n : k, a.data(), CUDA_R_8I, k, &zero,
                     workspace_, CUDA_R_32I, n, CUDA_R_32I,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("CoreX I8 GEMM failed");
    auto run = [&](auto v) {
      using T = decltype(v);
      ilu_i8::scale<<<std::min<size_t>(65535, (c.numel() + 255) / 256), 256, 0,
                      stream>>>(static_cast<const int*>(workspace_),
                                static_cast<const float*>(as.data()),
                                static_cast<const float*>(bs.data()),
                                static_cast<T*>(c.data()), c.numel(), n);
    };
    if (c.dtype() == DataType::kBFloat16)
      run(__nv_bfloat16{});
    else if (c.dtype() == DataType::kFloat32)
      run(float{});
    else
      run(__half{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("CoreX I8 epilogue failed");
  }

 private:
  size_t bytes_;
#ifdef ILUVATAR_DSV4_CUINFER
  v4_dense::SplitK split_;
  cuinferHandle_t dense_{};
#endif
  cublasHandle_t handle_{};
};
}  // namespace infini::ops
