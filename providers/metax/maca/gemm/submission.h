#pragma once

// Preserve the fixed default policy; full FP32 requests use an explicit compute type.
#include <infini/ops/runtime.h>

#include <mcblas/mcblas.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infini::ops::metax {

inline void check_gemm_status(mcblasStatus_t status, const char *operation) {
  if (status != MCBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(static_cast<int>(status)));
}

inline auto gemm_storage_type(DataType dtype) {
  if (dtype == DataType::kFloat16)
    return MACA_R_16F;
  if (dtype == DataType::kBFloat16)
    return MACA_R_16BF;
  return MACA_R_32F;
}

inline auto gemm_compute_type(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16
      ? MCBLAS_COMPUTE_32F : MCBLAS_COMPUTE_32F_FAST_TF32;
}

class GemmSubmission {
  struct Matrix {
    explicit Matrix(const Tensor &tensor)
        : leading(std::max(tensor.stride(-2), tensor.stride(-1))),
          batch_stride(tensor.strides().size() > 2 ? tensor.stride(-3) : 0),
          row_major(tensor.stride(-1) == 1) {}
    Tensor::Stride leading;
    Tensor::Stride batch_stride;
    bool row_major;
  };

public:
  GemmSubmission(const Tensor &a, const Tensor &b, const Tensor &y, bool transpose_a)
      : a_(a), b_(b), y_(y), m_(y.size(-2)), n_(y.size(-1)),
        k_(a.size(transpose_a ? -2 : -1)),
        batch_(y.strides().size() > 2 ? y.size(-3) : 1) {}

  static void bind_stream(mcblasHandle_t handle, mcStream_t stream) {
    check_gemm_status(mcblasSetStream(handle, stream), "setting the GEMM stream");
  }

  void run(mcblasHandle_t handle, const Tensor &a, const Tensor &b, const Tensor &y,
           int transpose_a, int transpose_b, float alpha, float beta,
           bool full_fp32 = false) const {
    // mcBLAS is column-major. Reverse the operands for a row-major output.
    const bool swap = y_.row_major;
    const bool left_transpose = swap ? b_.row_major == transpose_b : a_.row_major != transpose_a;
    const bool right_transpose = swap ? a_.row_major == transpose_a : b_.row_major != transpose_b;
    const Tensor &left = swap ? b : a;
    const Tensor &right = swap ? a : b;
    const Matrix &left_layout = swap ? b_ : a_;
    const Matrix &right_layout = swap ? a_ : b_;
    check_gemm_status(mcblasGemmStridedBatchedEx(
                          handle, left_transpose ? MCBLAS_OP_T : MCBLAS_OP_N,
                          right_transpose ? MCBLAS_OP_T : MCBLAS_OP_N,
                          swap ? n_ : m_, swap ? m_ : n_, k_, &alpha,
                          left.data(), gemm_storage_type(left.dtype()), left_layout.leading,
                          left_layout.batch_stride, right.data(), gemm_storage_type(right.dtype()),
                          right_layout.leading, right_layout.batch_stride, &beta,
                          const_cast<void *>(y.data()), gemm_storage_type(y.dtype()), y_.leading,
                          y_.batch_stride, batch_,
                          full_fp32 ? MCBLAS_COMPUTE_32F : gemm_compute_type(y.dtype()),
                          MCBLAS_GEMM_DEFAULT),
                      "submitting GEMM");
  }

private:
  Matrix a_, b_, y_;
  Tensor::Size m_, n_, k_, batch_;
};

} // namespace infini::ops::metax
