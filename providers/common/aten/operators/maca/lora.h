#pragma once
#include <mcblas/mcblas.h>

namespace infini::ops::aten_ops::maca {
// Submit the long GEMM first. Both products use the handle bound to
// the current stream, without creating a pair of transposed ATen views.
template<class Args>
bool project_pair(const Args &a) {
  const auto rows = a.x.size(0), f = a.x.size(1), h = a.w.size(0);
  if (rows > 384 || f > 65536 || h > 4096 || f % 64 || h % 64 ||
      !a.x.IsContiguous() || !a.w.IsContiguous() || !a.a.IsContiguous() ||
      !a.y.IsContiguous() || !a.z.IsContiguous()) return false;
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  mcblasPointerMode_t mode;
  if (mcblasGetPointerMode(handle, &mode) != MCBLAS_STATUS_SUCCESS ||
      mode != MCBLAS_POINTER_MODE_HOST) return false;
  auto project = [&](const Tensor &out, const Tensor &weight) {
    const float one = 1.f, zero = 0.f;
    const int cols = weight.size(0);
    const auto status = mcblasGemmEx(
        handle, MCBLAS_OP_T, MCBLAS_OP_N, cols, rows, f, &one,
        weight.data(), MACA_R_16BF, f, a.x.data(), MACA_R_16BF, f, &zero,
        const_cast<void *>(out.data()), MACA_R_16BF, cols,
        MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT);
    TORCH_CHECK(status == MCBLAS_STATUS_SUCCESS, "mcBLAS projection failed: ", int(status));
  };
  project(a.y, a.w);
  project(a.z, a.a);
  return true;
}
} // namespace infini::ops::aten_ops::maca
