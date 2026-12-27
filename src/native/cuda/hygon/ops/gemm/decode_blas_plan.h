#pragma once
#include "small_blas_plan.h"
#if __has_include(<rocblas/rocblas.h>)
namespace infini::ops::hygon_decode_plan {
// Prepared outside graph capture. The version/solution guards retain the
// ordinary provider when the installed gfx936 library does not match.
class Plan {
  struct OwnedHandle : hygon_small_plan::Handle {
    mutable void* stream = nullptr;
    mutable bool bound = false;
    explicit OwnedHandle(int device) : hygon_small_plan::Handle(device) {}
  };
  // A separate owner for each plan keeps asynchronous callers from sharing
  // workspace. Copies share the stream binding as well as the handle.
  std::shared_ptr<OwnedHandle> handle_;
  static constexpr int kM = 3, kN = 6144, kK = 1024, kSolution = 20543;
  static bool separate(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<uintptr_t>(a.data());
    const auto y = reinterpret_cast<uintptr_t>(b.data());
    return x <= y ? y - x >= a.numel() * 2 : x - y >= b.numel() * 2;
  }

 public:
  static bool layout(const Tensor& a, const Tensor& b, const Tensor& y) {
    return a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
           a.dtype() == DataType::kBFloat16 && b.dtype() == a.dtype() &&
           y.dtype() == a.dtype() && a.size(0) == kM && a.size(1) == kK &&
           b.size(0) == kK && b.size(1) == kN && y.size(0) == kM &&
           y.size(1) == kN && a.stride(0) == kK && a.stride(1) == 1 &&
           b.stride(0) == 1 && b.stride(1) == kK && y.stride(0) == kN &&
           y.stride(1) == 1 &&
           reinterpret_cast<uintptr_t>(a.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(b.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(y.data()) % 16 == 0 && separate(a, y) &&
           separate(b, y);
  }
  Plan(const Tensor& a, const Tensor& b, Tensor y) {
    if (!layout(a, b, y)) return;
    const auto& api = hygon_small_plan::Api::Get();
    if (!api.valid) return;
    int device = -1;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        !std::strstr(prop.name, "gfx936"))
      return;
    auto h = std::make_shared<OwnedHandle>(device);
    if (!h->value) return;
    const float alpha = 1, beta = 0;
    rocblas_int size = 0;
    auto query = [&](rocblas_int* ids) {
      return api.rocblas_gemm_ex_get_solutions_(
          h->value, rocblas_operation_transpose, rocblas_operation_none, kN, kM,
          kK, &alpha, b.data(), rocblas_datatype_bf16_r, kK, a.data(),
          rocblas_datatype_bf16_r, kK, &beta, y.data(), rocblas_datatype_bf16_r,
          kN, y.data(), rocblas_datatype_bf16_r, kN, rocblas_datatype_f32_r,
          rocblas_gemm_algo_solution_index, 0, ids, &size);
    };
    if (query(nullptr) != rocblas_status_success || size <= 0 || size > 16384)
      return;
    std::vector<rocblas_int> ids(size);
    if (query(ids.data()) != rocblas_status_success) return;
    if (std::find(ids.begin(), ids.end(), kSolution) == ids.end()) return;
    const auto start_query =
        reinterpret_cast<decltype(&rocblas_start_device_memory_size_query)>(
            dlsym(api.library, "rocblas_start_device_memory_size_query"));
    const auto stop_query =
        reinterpret_cast<decltype(&rocblas_stop_device_memory_size_query)>(
            dlsym(api.library, "rocblas_stop_device_memory_size_query"));
    if (!start_query || !stop_query ||
        start_query(h->value) != rocblas_status_success)
      return;
    const auto query_status = api.rocblas_gemm_ex_(
        h->value, rocblas_operation_transpose, rocblas_operation_none, kN, kM,
        kK, &alpha, b.data(), rocblas_datatype_bf16_r, kK, a.data(),
        rocblas_datatype_bf16_r, kK, &beta, y.data(), rocblas_datatype_bf16_r,
        kN, y.data(), rocblas_datatype_bf16_r, kN, rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, kSolution, 0);
    size_t required = 0;
    const auto stop_status = stop_query(h->value, &required);
    if (stop_status != rocblas_status_success ||
        (query_status != rocblas_status_success &&
         query_status != rocblas_status_size_unchanged &&
         query_status != rocblas_status_size_increased) ||
        required > 64 * 1024 * 1024)
      return;
    // A positive explicit size prevents automatic allocations during capture.
    // Avoid retaining the generic 64 MiB reserve for every model layer.
    if (api.rocblas_set_device_memory_size_(h->value,
                                            std::max<size_t>(required, 4096)) !=
        rocblas_status_success)
      return;
    handle_ = std::move(h);
  }
  bool run(const Tensor& a, const Tensor& b, Tensor y, void* stream) const {
    if (!handle_ || !layout(a, b, y) ||
        handle_->owner != std::this_thread::get_id())
      return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != handle_->device)
      return false;
    const auto& api = hygon_small_plan::Api::Get();
    if (handle_->bound && handle_->stream != stream) return false;
    if (!handle_->bound) {
      if (api.rocblas_set_stream_(handle_->value,
                                  reinterpret_cast<hipStream_t>(stream)) !=
          rocblas_status_success)
        throw std::runtime_error("setting decode GEMM plan stream failed");
      handle_->stream = stream;
      handle_->bound = true;
    }
    const float alpha = 1, beta = 0;
    if (api.rocblas_gemm_ex_(
            handle_->value, rocblas_operation_transpose, rocblas_operation_none,
            kN, kM, kK, &alpha, b.data(), rocblas_datatype_bf16_r, kK, a.data(),
            rocblas_datatype_bf16_r, kK, &beta, y.data(),
            rocblas_datatype_bf16_r, kN, y.data(), rocblas_datatype_bf16_r, kN,
            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, kSolution,
            0) != rocblas_status_success)
      throw std::runtime_error("executing decode GEMM plan failed");
    return true;
  }
};
}  // namespace infini::ops::hygon_decode_plan
#else
namespace infini::ops::hygon_decode_plan {
struct Plan {
  Plan(const Tensor&, const Tensor&, const Tensor&) {}
  bool run(const Tensor&, const Tensor&, const Tensor&, void*) const {
    return false;
  }
};
}  // namespace infini::ops::hygon_decode_plan
#endif
