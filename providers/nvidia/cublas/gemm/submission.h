#pragma once

#include <infini/ops/runtime.h>

#include "../common/handle_owner.h"

#include <algorithm>
#include <limits>

namespace infini::ops::nvidia {

inline bool gemm_blas_layout(const Tensor &tensor) {
  constexpr auto limit = std::numeric_limits<int>::max();
  const auto rows = tensor.size(-2), cols = tensor.size(-1);
  const auto row_stride = tensor.stride(-2), col_stride = tensor.stride(-1);
  if (rows > limit || cols > limit || row_stride > limit || col_stride > limit ||
      (tensor.ndim() == 3 && tensor.size(0) > limit))
    return false;
  return col_stride == 1 ? row_stride >= static_cast<Tensor::Stride>(cols)
                         : row_stride == 1 && col_stride >= static_cast<Tensor::Stride>(rows);
}

class GemmSubmission {
  struct Matrix {
    explicit Matrix(const Tensor &tensor)
        : leading(std::max(tensor.stride(-2), tensor.stride(-1))),
          batch_stride(tensor.ndim() > 2 ? tensor.stride(-3) : 0),
          unit_column_stride(tensor.stride(-1) == 1) {}

    Tensor::Stride leading, batch_stride;
    bool unit_column_stride;
  };

public:
  GemmSubmission(const Tensor &a, const Tensor &b, const Tensor &y, bool trans_a,
                 bool allow_reduced_precision_reduction = false)
      : a_(a), b_(b), y_(y), m_(y.size(-2)), n_(y.size(-1)),
        k_(a.size(trans_a ? -2 : -1)), batch_(y.ndim() > 2 ? y.size(-3) : 1),
        handle_(NvidiaGemmHandle::Acquire(y.device().index(), math_mode(y.dtype(), allow_reduced_precision_reduction))) {}

  const std::shared_ptr<NvidiaGemmHandle> &lease() const { return handle_; }

  cublasHandle_t bind_stream(void *stream) const {
    const auto handle = handle_->get();
    checked(cublasSetStream(handle, static_cast<cudaStream_t>(stream)),
            "setting the GEMM stream");
    return handle;
  }

  void submit(cublasHandle_t handle, const Tensor &a, const Tensor &b, const Tensor &y,
              float alpha, float beta, int trans_a, int trans_b, bool full_fp32) const {
    // cuBLAS takes column-major matrices. A row-major output submits
    // the transposed result by reversing the input order.
    const bool swap = y_.unit_column_stride;
    const auto op_a = swap ? (b_.unit_column_stride == trans_b) : (a_.unit_column_stride != trans_a);
    const auto op_b = swap ? (a_.unit_column_stride == trans_a) : (b_.unit_column_stride != trans_b);
    const Tensor &left = swap ? b : a, &right = swap ? a : b;
    const Matrix &left_layout = swap ? b_ : a_, &right_layout = swap ? a_ : b_;
    const auto dtype = y.dtype();
    const auto compute = full_fp32 || dtype == DataType::kFloat16 || dtype == DataType::kBFloat16
                             ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
    checked(cublasGemmStridedBatchedEx(
                handle, op_a ? CUBLAS_OP_T : CUBLAS_OP_N, op_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                swap ? n_ : m_, swap ? m_ : n_, k_, &alpha,
                left.data(), storage_type(left.dtype()), left_layout.leading, left_layout.batch_stride,
                right.data(), storage_type(right.dtype()), right_layout.leading, right_layout.batch_stride,
                &beta, const_cast<void *>(y.data()), storage_type(dtype), y_.leading, y_.batch_stride,
                batch_, compute, CUBLAS_GEMM_DEFAULT),
            "submitting GEMM");
  }

private:
  static cublasMath_t math_mode(DataType dtype, bool allow) {
    if (allow && (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16))
      return CUBLAS_DEFAULT_MATH;
    return static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH |
                                    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
  }
  static cudaDataType_t storage_type(DataType dtype) {
    if (dtype == DataType::kFloat16)
      return CUDA_R_16F;
    if (dtype == DataType::kBFloat16)
      return CUDA_R_16BF;
    return CUDA_R_32F;
  }

  static void checked(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error(std::string(operation) + " failed: " +
                               std::to_string(static_cast<int>(status)));
  }

  Matrix a_, b_, y_;
  Tensor::Size m_, n_, k_, batch_;
  std::shared_ptr<NvidiaGemmHandle> handle_;
};

} // namespace infini::ops::nvidia
