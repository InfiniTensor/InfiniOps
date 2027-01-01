#ifndef INFINI_OPS_ILUVATAR_BLAS_H_
#define INFINI_OPS_ILUVATAR_BLAS_H_

#include <utility>

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

// clang-format off
#include "cublas_v2.h"
// clang-format on

#if __has_include(<ixinfer.h>)
#include "ixinfer.h"
#define INFINIOPS_HAS_CUINFER_GROUP_GEMM 1
#endif

#include "data_type.h"
#include "native/cuda/blas.h"
#include "native/cuda/iluvatar/blas_utils.h"
#include "native/cuda/iluvatar/runtime_.h"

namespace infini::ops {

template <>
struct Blas<Device::Type::kIluvatar> : public Runtime<Device::Type::kIluvatar> {
  using BlasHandle = cublasHandle_t;

  static constexpr auto BLAS_OP_N = CUBLAS_OP_N;

  static constexpr auto BLAS_OP_T = CUBLAS_OP_T;

  static constexpr auto R_16F = CUDA_R_16F;

  static constexpr auto R_16BF = CUDA_R_16BF;

  static constexpr auto R_32F = CUDA_R_32F;

  // Iluvatar uses `cudaDataType` for `computeType`, so we use `CUDA_R_32F`
  // instead of `CUBLAS_COMPUTE_32F_FAST_TF32`.
  static constexpr auto BLAS_COMPUTE_32F = CUDA_R_32F;

  static constexpr auto BLAS_COMPUTE_32F_FAST_TF32 = CUDA_R_32F;

  // Iluvatar uses `CUBLAS_GEMM_DEFAULT_TENSOR_OP` instead of
  // `CUBLAS_GEMM_DEFAULT`.
  static constexpr auto BLAS_GEMM_DEFAULT = CUBLAS_GEMM_DEFAULT_TENSOR_OP;

  static constexpr auto BlasCreate = cublasCreate;

  static constexpr auto BlasSetStream = cublasSetStream;

  static constexpr auto BlasDestroy = cublasDestroy;

  static constexpr auto BlasGemmStridedBatchedEx = [](auto&&... args) {
    return cublasGemmStridedBatchedEx(std::forward<decltype(args)>(args)...);
  };

#if defined(INFINIOPS_HAS_CUINFER_GROUP_GEMM)
 private:
  struct CuinferApi {
    void* library = dlopen("libcuinfer.so.7", RTLD_NOW | RTLD_LOCAL);

    template <typename T>
    T Load(const char* name) const {
      return library ? reinterpret_cast<T>(dlsym(library, name)) : nullptr;
    }

    decltype(&cuinferCreate) create = Load<decltype(create)>("cuinferCreate");
    decltype(&cuinferDestroy) destroy =
        Load<decltype(destroy)>("cuinferDestroy");
    decltype(&cuinferSetStream) set_stream =
        Load<decltype(set_stream)>("cuinferSetStream");
    decltype(&cuinferCustomGemmHostParamInit) host_init =
        Load<decltype(host_init)>("cuinferCustomGemmHostParamInit");
    decltype(&cuinferCustomGemmDeviceParamInit) device_init =
        Load<decltype(device_init)>("cuinferCustomGemmDeviceParamInit");
    decltype(&cuinferGetCustomGemmExWorkspaceWithParam) workspace_ex =
        Load<decltype(workspace_ex)>("cuinferGetCustomGemmExWorkspaceWithParam");
    decltype(&cuinferCustomGemmEx) gemm_ex =
        Load<decltype(gemm_ex)>("cuinferCustomGemmEx");
    decltype(&cuinferGetErrorString) get_error =
        Load<decltype(get_error)>("cuinferGetErrorString");
    decltype(&cuinferCustomGroupGemm) group_gemm =
        Load<decltype(group_gemm)>("cuinferCustomGroupGemm");
    decltype(&cuinferGetCustomGemmWorkspace) workspace_i8 =
        Load<decltype(workspace_i8)>("cuinferGetCustomGemmWorkspace");
    decltype(&cuinferCustomGemm) gemm_i8 =
        Load<decltype(gemm_i8)>("cuinferCustomGemm");

    bool ready() const {
      return library && create && destroy && set_stream && host_init &&
             device_init && workspace_ex && gemm_ex && get_error && group_gemm;
    }

    bool ready_w8() const {
      return library && create && destroy && set_stream && host_init &&
             device_init && workspace_i8 && gemm_i8;
    }
  };

  struct CuinferContext {
    const CuinferApi& api;
    cuinferHandle_t handle{};
    std::vector<int> expert_counts;
    void* workspace = nullptr;
    size_t workspace_size = 0;
    int workspace_m = 0;
    int workspace_n = 0;
    int workspace_k = 0;
    size_t workspace_required = 0;
    int w8_workspace_m = 0;
    int w8_workspace_n = 0;
    int w8_workspace_k = 0;
    size_t w8_workspace_required = 0;

    explicit CuinferContext(const CuinferApi& api_) : api(api_) {}
    CuinferContext(const CuinferContext&) = delete;
    ~CuinferContext() {
      if (workspace) cudaFree(workspace);
      if (handle) api.destroy(handle);
    }
  };

  static const CuinferApi& GetCuinferApi() {
    static const CuinferApi api;
    return api;
  }

  static CuinferContext& GetCuinferContext(const CuinferApi& api) {
    thread_local CuinferContext context(api);
    return context;
  }

 public:
  // Submit one packed BF16 MoE projection through CoreX's grouped GEMM. The
  // packed input/output buffers use the same expert-prefix layout as the
  // generic CudaMoeFusedDense implementation. `expert_counts` is host memory
  // because cuinfer consumes the variable row counts from its host parameter.
  static bool TryCuinferGroupedGemm(void* stream, int out_features,
                                    int rows, int in_features, const void* a,
                                    void* b, void* c, float beta,
                                    const std::vector<int>& expert_counts,
                                    const void* device_counts = nullptr,
                                    bool decode = false) {
    if (rows <= 0 || out_features <= 0 || in_features <= 0 || beta != 0.0f)
      return false;
    const auto& api = GetCuinferApi();
    if (!api.ready()) return false;

    int device = -1;
    auto queue = static_cast<cudaStream_t>(stream);
    if (!queue || cudaGetDevice(&device) != cudaSuccess) return false;
    auto& context = GetCuinferContext(api);
    if (!context.handle &&
        api.create(&context.handle) != CUINFER_STATUS_SUCCESS)
      return false;
    if (api.set_stream(context.handle, queue) != CUINFER_STATUS_SUCCESS)
      return false;

    cuinferQuantGEMMHostParam host{};
    cuinferQuantGEMMDeviceParam device_param{};
    api.host_init(&host);
    api.device_init(&device_param);
    // Type 5 is the CoreX W16A16 prefill group-GEMM mode used by vLLM's
    // Iluvatar backend. Type 2 is its decode GEMMEx mode and reads the row
    // counts from device_param.nSize without a host synchronization.
    host.type = decode ? 2u : 5u;
    // Keep the counts alive after this call. CoreX may consume nSize while
    // enqueueing the asynchronous grouped kernel, and the caller's temporary
    // vector is otherwise destroyed as soon as this function returns.
    // Decode uses the device-side route counts and does not consume the host
    // vector. Avoid copying a per-layer temporary in that path. Prefill keeps
    // a persistent copy because cuinfer reads host.nSize asynchronously.
    if (!decode) context.expert_counts = expert_counts;
    host.expertCount = static_cast<unsigned>(context.expert_counts.size());
    if (decode) host.expertCount = static_cast<unsigned>(expert_counts.size());
    host.nSize = decode ? nullptr : context.expert_counts.data();
    device_param.nSize = decode ? device_counts : nullptr;

    const float alpha = 1.0f;
    const int64_t stride_a = static_cast<int64_t>(out_features) * in_features;
    const int64_t stride_b = static_cast<int64_t>(rows) * in_features;
    const int64_t stride_c = static_cast<int64_t>(rows) * out_features;
    cuinferStatus_t status = CUINFER_STATUS_INTERNAL_ERROR;
    if (decode) {
      if (!device_counts) return false;
      size_t required_workspace = context.workspace_required;
      if (context.workspace_m != out_features || context.workspace_n != rows ||
          context.workspace_k != in_features || required_workspace == 0) {
        status = api.workspace_ex(
            out_features, rows, in_features, CUINFER_OP_T, CUINFER_OP_N, 1,
            CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
            &host, CUINFER_BLAS_GEMM_CUSTOM_NONE, &required_workspace);
        if (status != CUINFER_STATUS_SUCCESS) return false;
        context.workspace_m = out_features;
        context.workspace_n = rows;
        context.workspace_k = in_features;
        context.workspace_required = required_workspace;
      } else {
        status = CUINFER_STATUS_SUCCESS;
      }
      if (std::getenv("INFINIOPS_CUINFER_DEBUG"))
        std::fprintf(stderr, "[infiniops] cuinfer ex workspace status=%d bytes=%zu\n",
                     static_cast<int>(status), required_workspace);
      if (required_workspace > context.workspace_size) {
        if (context.workspace) cudaFree(context.workspace);
        context.workspace = nullptr;
        context.workspace_size = 0;
        if (cudaMalloc(&context.workspace, required_workspace) != cudaSuccess)
          return false;
        context.workspace_size = required_workspace;
      }
      // CoreX's GEMMEx kernel reads the workspace from the device parameter
      // structure as well as from the final API argument.
      device_param.workspace = context.workspace;
      status = api.gemm_ex(
          context.handle, queue, CUINFER_POINTER_MODE_HOST, CUINFER_OP_T,
          CUINFER_OP_N, out_features, rows, in_features, &alpha, a,
          CUDA_R_16BF, in_features, stride_a, b, CUDA_R_16BF, in_features,
          stride_b, &beta, c, CUDA_R_16BF, out_features, stride_c, 1,
          CUDA_R_32F, CUDA_R_32F, &host, &device_param,
          CUINFER_BLAS_GEMM_CUSTOM_NONE, context.workspace);
    } else {
      status = api.group_gemm(
          context.handle, queue, CUINFER_POINTER_MODE_HOST, CUINFER_OP_T,
          CUINFER_OP_N, out_features, rows, in_features, &alpha, a,
          CUDA_R_16BF, in_features, stride_a, b, CUDA_R_16BF, in_features,
          stride_b, &beta, c, CUDA_R_16BF, out_features, stride_c, 1,
          CUDA_R_32F, CUDA_R_32F, &host,
          &device_param, CUINFER_BLAS_GEMM_CUSTOM_NONE);
    }
    if (std::getenv("INFINIOPS_CUINFER_DEBUG")) {
      static thread_local int debug_calls = 0;
      if (debug_calls++ < 4) {
        std::fprintf(stderr,
                     "[infiniops] cuinfer group m=%d n=%d k=%d experts=%u "
                     "status=%d counts=",
                     out_features, rows, in_features, host.expertCount,
                     static_cast<int>(status));
        for (unsigned i = 0; i < host.expertCount; ++i)
          std::fprintf(stderr, "%d%s", context.expert_counts[i],
                       i + 1 == host.expertCount ? "" : ",");
        std::fprintf(stderr, "\n");
        if (api.get_error)
          std::fprintf(stderr, "[infiniops] cuinfer status text: %s\n",
                       api.get_error(status));
      }
    }
    return status == CUINFER_STATUS_SUCCESS;
  }

  static constexpr bool kHasCuinferGroupedGemm = true;

  // Submit an NN-layout INT8 W8A8 MoE projection through the same cuinfer
  // custom GEMM interface used by vLLM.  `a` is stored as [expert, K, N],
  // `b` as [rows, K], and `c` as [rows, N].  The host route counts are exact
  // compact counts in expert order.  `input_scale` has one value per compact
  // row and `weight_scale` has one value per expert/output channel.
  static bool TryCuinferW8A8GroupedGemm(
      void* stream, int out_features, int rows, int in_features, const void* a,
      const void* input_scale, const void* weight_scale, const void* b, void* c,
      const std::vector<int>& expert_counts, float beta = 0.0f,
      const void* device_counts = nullptr) {
    if (rows <= 0 || out_features <= 0 || in_features <= 0 || beta != 0.0f)
      return false;
    const auto& api = GetCuinferApi();
    if (!api.ready_w8()) return false;
    auto queue = static_cast<cudaStream_t>(stream);
    if (!queue) return false;
    auto& context = GetCuinferContext(api);
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (!context.handle &&
        api.create(&context.handle) != CUINFER_STATUS_SUCCESS)
      return false;
    if (api.set_stream(context.handle, queue) != CUINFER_STATUS_SUCCESS)
      return false;

    cuinferQuantGEMMHostParam host{};
    cuinferQuantGEMMDeviceParam device_param{};
    api.host_init(&host);
    api.device_init(&device_param);
    // CoreX's W8A8 MoE custom GEMM uses type 2 for the NN run layout.
    host.type = 2u;
    context.expert_counts = expert_counts;
    host.expertCount = static_cast<unsigned>(context.expert_counts.size());
    // vLLM's production path keeps the per-expert counts on device.  This
    // avoids a stream synchronization in decode and lets cuinfer consume the
    // route histogram at launch time.  CoreX still requires a valid host nSize
    // pointer for type-2 W8A8, so retain the small host extent vector as well.
    host.nSize = context.expert_counts.data();
    device_param.nSize = device_counts;
    device_param.scale = input_scale;
    device_param.scaleEx = weight_scale;

    const float alpha = 1.0f;
    const int64_t stride_a = static_cast<int64_t>(out_features) * in_features;
    const int64_t stride_b = static_cast<int64_t>(rows) * in_features;
    const int64_t stride_c = static_cast<int64_t>(rows) * out_features;
    size_t required_workspace = context.w8_workspace_required;
    cuinferStatus_t status = CUINFER_STATUS_SUCCESS;
    if (context.w8_workspace_m != out_features ||
        context.w8_workspace_n != rows || context.w8_workspace_k != in_features ||
        required_workspace == 0) {
      status = api.workspace_i8(
          CUINFER_OP_N, CUINFER_OP_N, out_features, rows, in_features,
          CUDA_R_8I, out_features, stride_a, CUDA_R_8I, in_features, stride_b,
          CUDA_R_16BF, out_features, stride_c, 1, CUDA_R_32F, CUDA_R_32F,
          &required_workspace);
      if (status != CUINFER_STATUS_SUCCESS) return false;
      context.w8_workspace_m = out_features;
      context.w8_workspace_n = rows;
      context.w8_workspace_k = in_features;
      context.w8_workspace_required = required_workspace;
    }
    if (required_workspace > context.workspace_size) {
      if (context.workspace) cudaFree(context.workspace);
      context.workspace = nullptr;
      context.workspace_size = 0;
      if (cudaMalloc(&context.workspace, required_workspace) != cudaSuccess)
        return false;
      context.workspace_size = required_workspace;
    }
    device_param.workspace = context.workspace;
    const float zero = 0.0f;
    status = api.gemm_i8(
        context.handle, queue, CUINFER_POINTER_MODE_HOST, CUINFER_OP_N,
        CUINFER_OP_N, out_features, rows, in_features, &alpha, a, CUDA_R_8I,
        out_features, stride_a, b, CUDA_R_8I, in_features, stride_b, &zero, c,
        CUDA_R_16BF, out_features, stride_c, 1, CUDA_R_32F, CUDA_R_32F, &host,
        &device_param, CUINFER_BLAS_GEMM_CUSTOM_NONE);
    if (std::getenv("INFINIOPS_CUINFER_W8_DEBUG")) {
      static thread_local int debug_calls = 0;
      if (debug_calls++ >= 8) return status == CUINFER_STATUS_SUCCESS;
      std::fprintf(stderr,
                   "[infiniops] cuinfer w8 m=%d n=%d k=%d status=%d experts=%u\n",
                   out_features, rows, in_features, static_cast<int>(status),
                   host.expertCount);
    }
    return status == CUINFER_STATUS_SUCCESS;
  }

#else
 public:
  static constexpr bool kHasCuinferGroupedGemm = false;
#endif
};

}  // namespace infini::ops

#endif
