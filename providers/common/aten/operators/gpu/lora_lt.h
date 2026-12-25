#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>

namespace infini::ops::aten_ops::gpu {
namespace lora_detail {
// Keep one descriptor set per direction and host thread. The algorithm is
// for a device and shape, never for a particular tensor address or stream.
struct Projection {
  int device = -1;
  int64_t tokens = 0, features = 0, hidden = 0;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulPreference_t preference = nullptr;
  cublasLtMatmulAlgo_t algorithm{};
  bool supported = false;

  Projection() = default;
  Projection(const Projection &) = delete;
  Projection &operator=(const Projection &) = delete;
  ~Projection() { clear(); }
  void clear() {
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    preference = nullptr;
    desc = nullptr;
    a = b = c = nullptr;
  }

  bool select(cublasLtHandle_t handle, bool reverse) {
    clear();
    // Row-major XW^T and dY W are column-major W X^T and W^T dY^T.
    const auto op = reverse ? CUBLAS_OP_N : CUBLAS_OP_T;
    const auto m = reverse ? features : hidden, k = reverse ? hidden : features;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)) ||
        cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, features, hidden, features) ||
        cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, tokens, k) ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, tokens, m) ||
        cublasLtMatmulPreferenceCreate(&preference))
      return false;

    cublasLtMatmulHeuristicResult_t choices[8];
    int count = 0;
    if (cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, preference, 8, choices, &count))
      return false;
    // The default preference is zero workspace. On long gradients the
    // smaller token tile improves wave occupancy on SM80.
    bool found = false;
    for (int i = 0; i < count; ++i) {
      if (choices[i].state != CUBLAS_STATUS_SUCCESS || choices[i].workspaceSize) continue;
      int tile = 0;
      size_t n = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&choices[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                              &tile, sizeof(tile), &n)) continue;
      const bool preferred = reverse && tokens >= 320 && tile == CUBLASLT_MATMUL_TILE_128x128;
      if (!found || preferred) algorithm = choices[i].algo;
      found = true;
      if (preferred || !reverse || tokens < 320) break;
    }
    return found;
  }
};
} // namespace lora_detail

template<bool Reverse>
bool project_frozen(at::Tensor &out, const at::Tensor &x, const at::Tensor &w) {
  const auto tokens = x.size(0), features = w.size(1), hidden = w.size(0);
  if (tokens < 128 || tokens > 768 || features < 8192 || features > 24576 ||
      features % 256 || hidden < 2048 || hidden > 8192 || hidden % 256 ||
      !x.is_contiguous() || !w.is_contiguous() || !out.is_contiguous() ||
      ((reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(w.data_ptr()) |
        reinterpret_cast<uintptr_t>(out.data_ptr())) & 255))
    return false;
  const auto *prop = at::cuda::getCurrentDeviceProperties();
  if (prop->major != 8 || prop->minor != 0) return false;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  auto stream = c10::cuda::getCurrentCUDAStream();
  static thread_local lora_detail::Projection plan;
  if (plan.device != stream.device_index() || plan.tokens != tokens ||
      plan.features != features || plan.hidden != hidden) {
    plan.device = stream.device_index();
    plan.tokens = tokens;
    plan.features = features;
    plan.hidden = hidden;
    plan.supported = plan.select(handle, Reverse);
  }
  if (!plan.supported) return false;
  const float alpha = 1, beta = 0;
  auto status = cublasLtMatmul(handle, plan.desc, &alpha, w.data_ptr(), plan.a, x.data_ptr(), plan.b,
                               &beta, out.data_ptr(), plan.c, out.data_ptr(), plan.c, &plan.algorithm,
                               nullptr, 0, stream.stream());
  if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
  TORCH_CUDABLAS_CHECK(status);
  return true;
}
} // namespace infini::ops::aten_ops::gpu
