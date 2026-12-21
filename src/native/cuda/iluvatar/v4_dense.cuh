#pragma once
#include <ixinfer.h>

#include <stdexcept>

namespace infini::ops::v4_dense {
inline void CheckStatus(cuinferStatus_t s) {
  if (s) throw std::runtime_error(cuinferGetErrorString(s));
}

// CoreX dispatches the NN small-row GEMV path only through GemmEx.
// For short reductions or a wide output the tiled GEMM is faster.
inline bool UseGemv(int rows, int n, int k, bool trans) {
  return !trans && rows > 0 && rows <= 16 && k == 4096 && n <= k / 2 &&
         n % 128 == 0;
}

inline size_t Bytes(int rows, int n, int k, bool trans = true) {
  size_t bytes{};
  if (UseGemv(rows, n, k, trans)) {
    cuinferQuantGEMMHostParam host{};
    cuinferCustomGemmHostParamInit(&host);
    host.groupSize = -1;
    CheckStatus(cuinferGetCustomGemmExWorkspaceWithParam(
        n, rows, k, CUINFER_OP_N, CUINFER_OP_N, 1, CUDA_R_8I, CUDA_R_8I,
        CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, &host,
        CUINFER_BLAS_GEMM_CUSTOM_NONE, &bytes));
    return bytes;
  }
  CheckStatus(cuinferGetCustomGemmWorkspace(
      trans ? CUINFER_OP_T : CUINFER_OP_N, CUINFER_OP_N, n, rows, k, CUDA_R_8I,
      trans ? k : n, 1LL * n * k, CUDA_R_8I, k, 1LL * rows * k, CUDA_R_16BF, n,
      1LL * rows * n, 1, CUDA_R_32F, CUDA_R_32F, &bytes));
  return bytes;
}

inline void Run(cuinferHandle_t h, cudaStream_t stream, int rows, int n, int k,
                const void* w, const void* ws, const void* x, const void* xs,
                void* y, void* scratch, bool trans = true) {
  cuinferQuantGEMMHostParam host{};
  cuinferQuantGEMMDeviceParam dev{};
  cuinferCustomGemmHostParamInit(&host);
  cuinferCustomGemmDeviceParamInit(&dev);
  host.groupSize = -1;
  dev.scale = ws;
  dev.scaleEx = xs;
  constexpr float alpha = 1.f, beta = 0.f;
  CheckStatus(cuinferSetStream(h, stream));
  if (UseGemv(rows, n, k, trans)) {
    CheckStatus(cuinferCustomGemmEx(
        h, stream, CUINFER_POINTER_MODE_HOST, CUINFER_OP_N, CUINFER_OP_N, n,
        rows, k, &alpha, w, CUDA_R_8I, n, 1LL * n * k, x, CUDA_R_8I, k,
        1LL * rows * k, &beta, y, CUDA_R_16BF, n, 1LL * rows * n, 1, CUDA_R_32F,
        CUDA_R_32F, &host, &dev, CUINFER_BLAS_GEMM_CUSTOM_NONE, scratch));
    return;
  }
  dev.workspace = scratch;
  CheckStatus(cuinferCustomGemm(
      h, stream, CUINFER_POINTER_MODE_HOST, trans ? CUINFER_OP_T : CUINFER_OP_N,
      CUINFER_OP_N, n, rows, k, &alpha, w, CUDA_R_8I, trans ? k : n,
      1LL * n * k, x, CUDA_R_8I, k, 1LL * rows * k, &beta, y, CUDA_R_16BF, n,
      1LL * rows * n, 1, CUDA_R_32F, CUDA_R_32F, &host, &dev,
      CUINFER_BLAS_GEMM_CUSTOM_NONE));
}
}  // namespace infini::ops::v4_dense
