#ifndef INFINI_OPS_MOORE_GEMM_MUBLAS_H_
#define INFINI_OPS_MOORE_GEMM_MUBLAS_H_

#include <mudnncxx/mudnn.h>

#include "native/cuda/moore/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMoore>
    : public BlasGemm<Blas<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  using BlasGemm<Blas<Device::Type::kMoore>>::BlasGemm;
  using Base = BlasGemm<Blas<Device::Type::kMoore>>;
  using Base::operator();

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    // Dense projections with row-major activations and transposed packed
    // weights. Retain the BLAS provider for batched, strided or scaled GEMMs.
    if (!c && a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
        a.dtype() == DataType::kBFloat16 && b.dtype() == a.dtype() &&
        y.dtype() == a.dtype() && alpha.value_or(alpha_) == 1.f &&
        !trans_a.value_or(trans_a_) && !trans_b.value_or(trans_b_) &&
        a.IsContiguous() && y.IsContiguous() && b.stride(0) == 1 &&
        b.stride(1) == a.size(1) && b.size(0) == a.size(1) &&
        y.size(0) == a.size(0) && y.size(1) == b.size(1) && a.size(0) > 0 &&
        a.size(0) <= 16 &&
        ((a.size(1) == 4096 && (b.size(1) == 128 || b.size(1) == 1280 ||
                                b.size(1) == 18992 || b.size(1) == 151936)) ||
         (a.size(1) == 1024 && b.size(1) == 4096) ||
         (a.size(1) == 8192 && (b.size(1) == 3072 || b.size(1) == 7392 ||
                                b.size(1) == 9181)) ||
         ((a.size(1) == 1024 || a.size(1) == 3696) && b.size(1) == 8192))) {
      namespace dnn = musa::dnn;
      const auto check = [](dnn::Status status) {
        if (status != dnn::Status::SUCCESS)
          throw std::runtime_error("Moore decode GEMM failed: " +
                                   std::to_string(static_cast<int>(status)));
      };
      dnn::Handle handle(a.device().index());
      check(handle.SetStream(static_cast<musaStream_t>(stream_)));
      const int64_t m = a.size(0), n = b.size(1), k = a.size(1);
      dnn::Tensor x, w, out;
      auto describe = [&](dnn::Tensor& desc, Tensor data, int64_t rows,
                          int64_t cols) {
        check(desc.SetType(dnn::Tensor::Type::BFLOAT16));
        check(desc.SetNdInfo({rows, cols}));
        check(desc.SetAddr(data.data()));
      };
      describe(x, a, m, k);
      describe(w, b, n, k);
      describe(out, y, m, n);
      dnn::MatMul mm;
      check(mm.SetTranspose(false, true));
      check(mm.SetComputeMode(dnn::MatMul::ComputeMode::TENSOR));
      check(mm.SetAlpha(1));
      check(mm.SetBeta(0));
      check(mm.Run(handle, out, x, w));
      return;
    }
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }

 protected:
  const void* GetAlphaPtr(const float& alpha, DataType dtype) const override {
    if (BlasUtils<Device::Type::kMoore>::GetComputeType(dtype) ==
        MUBLAS_COMPUTE_16F) {
      alpha_fp16_ = Float16::FromFloat(alpha);
      return &alpha_fp16_;
    }

    return &alpha;
  }

  const void* GetBetaPtr(const float& beta, DataType dtype) const override {
    if (BlasUtils<Device::Type::kMoore>::GetComputeType(dtype) ==
        MUBLAS_COMPUTE_16F) {
      beta_fp16_ = Float16::FromFloat(beta);
      return &beta_fp16_;
    }

    return &beta;
  }

 private:
  mutable Float16 alpha_fp16_{};

  mutable Float16 beta_fp16_{};
};

}  // namespace infini::ops

#endif
