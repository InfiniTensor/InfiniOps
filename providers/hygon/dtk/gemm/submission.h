#pragma once

// DTK BLAS submission derived from the frozen Hygon Gemm implementation.
#include <infini/ops/runtime.h>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infini::ops::hygon {

inline void check_gemm_status(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(static_cast<int>(status)));
}

inline cudaDataType_t gemm_storage_type(DataType dtype) {
  if (dtype == DataType::kFloat16)
    return CUDA_R_16F;
  if (dtype == DataType::kBFloat16)
    return CUDA_R_16BF;
  return CUDA_R_32F;
}

class GemmSubmission {
  struct Matrix {
    explicit Matrix(const Tensor &tensor)
        : leading(std::max(tensor.stride(-2), tensor.stride(-1))),
          batch_stride(tensor.strides().size() > 2 ? tensor.stride(-3) : 0),
          row_major(tensor.stride(-1) == 1) {}
    int leading;
    Tensor::Stride batch_stride;
    bool row_major;
  };

public:
  GemmSubmission(const Tensor &a, const Tensor &b, const Tensor &y, bool transpose_a)
      : a_(a), b_(b), y_(y), m_(y.size(-2)), n_(y.size(-1)),
        k_(a.size(transpose_a ? -2 : -1)),
        batch_(y.strides().size() > 2 ? y.size(-3) : 1) {}

  static void bind_stream(cublasHandle_t handle, cudaStream_t stream) {
    check_gemm_status(cublasSetStream(handle, stream), "setting the GEMM stream");
  }

  void run(cublasHandle_t handle, const Tensor &a, const Tensor &b, const Tensor &y,
           int transpose_a, int transpose_b, float alpha, float beta) const {
    // DTK BLAS is column-major. Reverse the operands for a row-major output.
    const bool swap = y_.row_major;
    const bool left_transpose = swap ? b_.row_major == transpose_b : a_.row_major != transpose_a;
    const bool right_transpose = swap ? a_.row_major == transpose_a : b_.row_major != transpose_b;
    const Tensor &left = swap ? b : a;
    const Tensor &right = swap ? a : b;
    const Matrix &left_layout = swap ? b_ : a_;
    const Matrix &right_layout = swap ? a_ : b_;
    const int columns = swap ? m_ : n_;
    const auto submit = [&](const void *rhs, void *out, int width) {
      check_gemm_status(cublasGemmStridedBatchedEx(
                            handle, left_transpose ? CUBLAS_OP_T : CUBLAS_OP_N,
                            right_transpose ? CUBLAS_OP_T : CUBLAS_OP_N,
                            swap ? n_ : m_, width, k_, &alpha,
                            left.data(), gemm_storage_type(left.dtype()), left_layout.leading,
                            left_layout.batch_stride, rhs, gemm_storage_type(right.dtype()),
                            right_layout.leading, right_layout.batch_stride, &beta,
                            out, gemm_storage_type(y.dtype()), y_.leading, y_.batch_stride,
                            batch_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "submitting GEMM");
    };

    // DTK 26.04 can corrupt wide BF16 TN outputs after switching shapes.
    // Split independent BLAS columns only. Each dot product still covers all K.
    auto *out = const_cast<void *>(y.data());
    constexpr int tile = 64;
    if (batch_ == 1 && left_transpose && !right_transpose &&
        y.dtype() == DataType::kBFloat16 && columns > tile) {
      // The layout gate bounds both columns and leading dimensions by INT_MAX.
      for (int col = 0; col < columns;) {
        const int width = std::min(tile, columns - col);
        const auto offset = static_cast<std::int64_t>(col) * 2;
        submit(static_cast<const char *>(right.data()) + offset * right_layout.leading,
               static_cast<char *>(out) + offset * y_.leading, width);
        col += width;
      }
    } else {
      submit(right.data(), out, columns);
    }
  }

private:
  Matrix a_, b_, y_;
  int m_, n_, k_, batch_;
};

} // namespace infini::ops::hygon
