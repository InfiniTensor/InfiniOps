#pragma once
#include <cublas_v2.h>

namespace infini::ops::iluvatar_i8 {

// Keep the integer product independent of the IVCore11 scale order.
static __global__ void Finish(__nv_bfloat16* y, const int4* dots,
                              const float* sx, const float4* sw, int cols) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int4 v = dots[i];
  const float x = sx[i / cols];
  const float4 w = sw[i % cols];
  __nv_bfloat16 result[4] = {
      __float2bfloat16(ScaleDot(v.x, x, w.x, 2048, true)),
      __float2bfloat16(ScaleDot(v.y, x, w.y, 2048, true)),
      __float2bfloat16(ScaleDot(v.z, x, w.z, 2048, true)),
      __float2bfloat16(ScaleDot(v.w, x, w.w, 2048, true))};
  reinterpret_cast<uint2*>(y)[i] = __builtin_bit_cast(uint2, result);
}

// One handle per worker. Use the native tile on another device, in capture,
// or when the caller does not supply a suitable scratch buffer.
struct Prefill {
  cublasHandle_t handle{};
  int device = -1;

  ~Prefill() {
    int saved;
    if (!handle || cudaGetDevice(&saved) != cudaSuccess ||
        (saved != device && cudaSetDevice(device) != cudaSuccess))
      return;
    cublasDestroy(handle);
    if (saved != device) cudaSetDevice(saved);
  }

  bool Run(Tensor y, Tensor a, Tensor sx, Tensor b, Tensor sw, void* tmp,
           cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    if (!stream || cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
        status != cudaStreamCaptureStatusNone)
      return false;
    if (!handle) {
      cublasHandle_t fresh{};
      if (cublasCreate(&fresh) != CUBLAS_STATUS_SUCCESS) return false;
      device = y.device().index();
      handle = fresh;
    }
    if (y.device().index() != device ||
        cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
      return false;
    const int n = y.size(1), k = a.size(1), one = 1, zero = 0;
    if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, 2048, k, &one,
                     b.data(), CUDA_R_8I, k, a.data(), CUDA_R_8I, k, &zero, tmp,
                     CUDA_R_32I, n, CUDA_R_32I,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Iluvatar INT8 prefill GEMM failed");
    Finish<<<2 * n, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(y.data()), static_cast<const int4*>(tmp),
        static_cast<const float*>(sx.data()),
        static_cast<const float4*>(sw.data()), n / 4);
    return true;
  }
};
}  // namespace infini::ops::iluvatar_i8
