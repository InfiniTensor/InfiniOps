#pragma once

// DTK BLAS submission derived from the frozen Hygon Gemm implementation.
#include <infini/ops/runtime.h>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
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
        batch_(y.strides().size() > 2 ? y.size(-3) : 1) {
    // Cache the measured gfx936 TN choice for this plan only. The same
    // dimensions with a row-major weight represent an NN gradient.
    vision_up_ = m_ == 4096 && n_ == 4304 && k_ == 1152 && !transpose_a &&
                 y.dtype() == DataType::kBFloat16 && a.ndim() == 2 && b.ndim() == 2 &&
                 y.ndim() == 2 && a_.row_major && !b_.row_major && y_.row_major &&
                 a_.leading == k_ && b_.leading == k_ && y_.leading == n_ && is_gfx936();
  }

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

    // DTK 26.04 can corrupt wide BF16 TN and NN outputs after switching shapes.
    // Split independent BLAS columns only. Each dot product still covers all K.
    auto *out = const_cast<void *>(y.data());
    constexpr int tile = 64;
    if (batch_ == 1 && !right_transpose &&
        y.dtype() == DataType::kBFloat16 && columns > tile) {
      // DTK 26.04 uses one GSU1 MMAC launch for this compact up projection.
      // Overlapping reads are legal, but wide DTK submissions gave different
      // results for them. Recheck both compact spans on each rebind.
      if (vision_up_ && !transpose_b && alpha == 1.f && beta == 0.f) {
        const auto x = reinterpret_cast<std::uintptr_t>(a.data());
        const auto w = reinterpret_cast<std::uintptr_t>(b.data());
        const bool disjoint = x < w ? w - x >= a.numel() * sizeof(std::uint16_t)
                                    : x - w >= b.numel() * sizeof(std::uint16_t);
        if (disjoint && (x | w | reinterpret_cast<std::uintptr_t>(out)) % 16 == 0) {
          submit(right.data(), out, columns);
          return;
        }
      }
      // Only the compact vision TN projection keeps the 128-deep reduction
      // with 128 columns on gfx936. Batched tiles and the NN gradient select
      // different reductions. Check live addresses on every plan rebind.
      const bool down = m_ == 4096 && n_ == 1152 && k_ == 4304 && swap &&
                        left_transpose && !transpose_a && !transpose_b &&
                        a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
                        a_.leading == k_ && b_.leading == k_ && y_.leading == n_ &&
                        alpha == 1.f && beta == 0.f &&
                        (reinterpret_cast<std::uintptr_t>(a.data()) |
                         reinterpret_cast<std::uintptr_t>(b.data()) |
                         reinterpret_cast<std::uintptr_t>(out)) % 16 == 0 &&
                        is_gfx936();
      // The layout gate bounds both columns and leading dimensions by INT_MAX.
      for (int col = 0; col < columns;) {
        const int width = std::min(down ? 128 : tile, columns - col);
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
  static bool is_gfx936() {
    int ordinal = -1;
    cudaDeviceProp props{};
    if (cudaGetDevice(&ordinal) != cudaSuccess ||
        cudaGetDeviceProperties(&props, ordinal) != cudaSuccess)
      return false;
    const auto *arch = std::strstr(props.name, "gfx936");
    return arch && (arch[6] == ':' || arch[6] == '\0');
  }

  Matrix a_, b_, y_;
  int m_, n_, k_, batch_;
  bool vision_up_;
};

} // namespace infini::ops::hygon
