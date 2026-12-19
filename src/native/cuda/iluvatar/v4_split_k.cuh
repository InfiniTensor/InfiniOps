#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace infini::ops::v4_dense {
namespace split_k_detail {
constexpr int kSplits = 8;

// CoreX accumulates these products in INT32. For K=4096 even
// 4096 * 128 * 128 fits, so the split does not affect the sum.
// Preserve the two distinct scaling orders of GEMV and GEMM.
static __global__ void Finish(const int* parts, const float* ws,
                              const float* xs, __nv_bfloat16* y, int n,
                              int cells, bool gemv) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * n + col;
  int acc = 0;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) acc += parts[i + cells * s];
  const float a = ws[col], b = xs[blockIdx.y];
  float z = gemv ? __fmul_rn(__fmul_rn(float(acc), a), b)
                 : __fmul_rn(__fmul_rn(float(acc), b), a);
  y[i] = __float2bfloat16_rn(z);
}
}  // namespace split_k_detail

// Only the narrow K-major BF16-output projections are bandwidth limited
// at low occupancy. Keep large prefill and short reductions on cuInfer.
class SplitK {
 public:
  SplitK() = default;
  SplitK(const SplitK&) = delete;
  SplitK& operator=(const SplitK&) = delete;
  ~SplitK() {
    if (handle_) cublasDestroy(handle_);
  }
  // Small GEMV batches use cuInfer. For larger batches split the K axis
  // when N leaves the last 1024-column tile half empty.
  size_t prepare(int rows, int n, int k, bool trans) {
    if (trans || k != 4096 || rows <= 8 || rows > 64 || n % 512 || n < 512 ||
        n > 2048 || (rows <= 16 && n != 512 && n != 1536))
      return 0;
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("CoreX split-K handle creation failed");
    return size_t(rows) * n * split_k_detail::kSplits * sizeof(int);
  }
  explicit operator bool() const { return handle_ != nullptr; }

  void run(cudaStream_t stream, int rows, int n, const void* w, const void* ws,
           const void* x, const void* xs, void* y, void* scratch) const {
    using namespace split_k_detail;
    constexpr int k = 4096, depth = k / kSplits;
    const int one = 1, zero = 0, cells = n * rows;
    if (cublasSetStream(handle_, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasGemmStridedBatchedEx(
            handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, depth, &one, w,
            CUDA_R_8I, n, n * depth, x, CUDA_R_8I, k, depth, &zero, scratch,
            CUDA_R_32I, n, cells, kSplits, CUDA_R_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("CoreX split-K INT8 projection failed");
    Finish<<<dim3(n / 256, rows), 256, 0, stream>>>(
        static_cast<const int*>(scratch), static_cast<const float*>(ws),
        static_cast<const float*>(xs), static_cast<__nv_bfloat16*>(y), n, cells,
        rows <= 16);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("CoreX split-K INT8 reduction failed");
  }

 private:
  cublasHandle_t handle_{};
};
}  // namespace infini::ops::v4_dense
