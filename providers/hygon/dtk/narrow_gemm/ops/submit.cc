#include "submit.h"
#include "../../gemm/handle_policy.h"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>

namespace infini::ops::hygon {
namespace {
struct Backend {
  using BlasHandle = rocblas_handle;
  static constexpr auto kSuccess = hipSuccess;
  static constexpr auto GetDevice = hipGetDevice;
  static constexpr auto SetDevice = hipSetDevice;
  static constexpr auto BlasCreate = rocblas_create_handle;
  static constexpr auto BlasDestroy = rocblas_destroy_handle;
};

} // namespace

void submit_tile128(int device, void *stream, const void *a, const void *b, void *y,
                    int h, int m, int k, int n, int b_row, int b_batch) {
  static thread_local GemmHandlePool<Backend> handles;
  auto handle = handles.get(device);
  if (rocblas_set_stream(handle, static_cast<hipStream_t>(stream)) != rocblas_status_success)
    throw std::runtime_error("binding narrow GEMM stream failed");
  constexpr auto nn = rocblas_operation_none;
  constexpr auto fp = rocblas_datatype_f32_r;
  constexpr int solution = 32298;
  const float one = 1.f, zero = 0.f;
  auto status = (rocblas_gemm_strided_batched_ex)(
      handle, nn, nn, n, m, k, &one,
      b, fp, b_row, b_batch,
      a, fp, k, m * k, &zero,
      y, fp, n, m * n, y, fp, n, m * n,
      h, fp, rocblas_gemm_algo_solution_index, solution, 0);
  auto unbind = rocblas_set_stream(handle, nullptr);
  if (status != rocblas_status_success || unbind != rocblas_status_success)
    throw std::runtime_error("narrow GEMM submission failed");
}
} // namespace infini::ops::hygon
