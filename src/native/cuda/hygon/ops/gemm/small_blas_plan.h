#pragma once
// Exact-version optional rocBLAS plan for the measured gfx936 small matrix.
// No handle allocation or solution enumeration occurs during graph capture.
#if __has_include(<rocblas/rocblas.h>)
#ifndef ROCBLAS_BETA_FEATURES_API
#define ROCBLAS_BETA_FEATURES_API
#endif
#include <dlfcn.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <thread>
#include <vector>
namespace infini::ops::hygon_small_plan {
struct Api {
  void* library = nullptr;
#define API(name) decltype(&name) name##_ = nullptr
  API(rocblas_create_handle);
  API(rocblas_destroy_handle);
  API(rocblas_set_stream);
  API(rocblas_set_device_memory_size);
  API(rocblas_gemm_ex_get_solutions);
  API(rocblas_gemm_ex);
  API(rocblas_get_version_string);
#undef API
  bool valid = false;
  Api() {
    library = dlopen("librocblas.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) return;
#define LOAD(name)                                                    \
  name##_ = reinterpret_cast<decltype(&name)>(dlsym(library, #name)); \
  if (!name##_) return
    LOAD(rocblas_create_handle);
    LOAD(rocblas_destroy_handle);
    LOAD(rocblas_set_stream);
    LOAD(rocblas_set_device_memory_size);
    LOAD(rocblas_gemm_ex_get_solutions);
    LOAD(rocblas_gemm_ex);
    LOAD(rocblas_get_version_string);
#undef LOAD
    char version[128] = {};
    valid = rocblas_get_version_string_(version, sizeof(version)) ==
                rocblas_status_success &&
            std::strcmp(version, "4.3.0.ef408db7-dirty") == 0;
  }
  static const Api& Get() {
    static const Api api;
    return api;
  }
};
struct Handle {
  rocblas_handle value = nullptr;
  int device = -1;
  std::thread::id owner = std::this_thread::get_id();
  explicit Handle(int d) : device(d) {
    const auto& api = Api::Get();
    if (!api.valid) return;
    if (api.rocblas_create_handle_(&value) != rocblas_status_success)
      value = nullptr;
    if (value && api.rocblas_set_device_memory_size_(value, 64 * 1024 * 1024) !=
                     rocblas_status_success) {
      api.rocblas_destroy_handle_(value);
      value = nullptr;
    }
  }
  ~Handle() {
    if (!value) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
    (void)Api::Get().rocblas_destroy_handle_(value);
    if (previous != device) (void)cudaSetDevice(previous);
  }
  static std::shared_ptr<Handle> Get(int d) {
    thread_local std::map<int, std::weak_ptr<Handle>> cache;
    auto ptr = cache[d].lock();
    if (!ptr) {
      ptr = std::make_shared<Handle>(d);
      if (ptr->value) cache[d] = ptr;
    }
    return ptr;
  }
};
class Plan {
  std::shared_ptr<Handle> handle_;
  rocblas_datatype dtype_{};
  int solution_ = 0;
  static bool separate(const Tensor& x, const Tensor& y) {
    auto a = reinterpret_cast<uintptr_t>(x.data()),
         b = reinterpret_cast<uintptr_t>(y.data());
    return a <= b ? b - a >= x.numel() * 2 : a - b >= y.numel() * 2;
  }

 public:
  static bool layout(const Tensor& a, const Tensor& b, const Tensor& y) {
    return a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
           a.size(0) == 128 && a.size(1) == 512 && b.size(0) == 512 &&
           b.size(1) == 512 && y.size(0) == 128 && y.size(1) == 512 &&
           (a.dtype() == DataType::kFloat16 ||
            a.dtype() == DataType::kBFloat16) &&
           a.dtype() == b.dtype() && a.dtype() == y.dtype() &&
           a.stride(0) == 512 && a.stride(1) == 1 && b.stride(0) == 512 &&
           b.stride(1) == 1 && y.stride(0) == 512 && y.stride(1) == 1 &&
           reinterpret_cast<uintptr_t>(a.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(b.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(y.data()) % 16 == 0 && separate(a, y) &&
           separate(b, y);
  }
  Plan(const Tensor& a, const Tensor& b, Tensor y) {
    if (!layout(a, b, y) || !Api::Get().valid) return;
    int device = -1;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        !std::strstr(prop.name, "gfx936"))
      return;
    auto h = Handle::Get(device);
    if (!h->value) return;
    dtype_ = a.dtype() == DataType::kFloat16 ? rocblas_datatype_f16_r
                                             : rocblas_datatype_bf16_r;
    const int wanted = a.dtype() == DataType::kFloat16 ? 22981 : 3071;
    float alpha = 1, beta = 0;
    rocblas_int size = 0;
    const auto& api = Api::Get();
    auto query = [&](rocblas_int* ids) {
      return api.rocblas_gemm_ex_get_solutions_(
          h->value, rocblas_operation_none, rocblas_operation_none, 512, 128,
          512, &alpha, b.data(), dtype_, 512, a.data(), dtype_, 512, &beta,
          y.data(), dtype_, 512, y.data(), dtype_, 512, rocblas_datatype_f32_r,
          rocblas_gemm_algo_solution_index, 0, ids, &size);
    };
    if (query(nullptr) != rocblas_status_success || size <= 0 || size > 16384)
      return;
    std::vector<rocblas_int> ids(size);
    if (query(ids.data()) != rocblas_status_success) return;
    if (std::find(ids.begin(), ids.end(), wanted) == ids.end()) return;
    handle_ = std::move(h);
    solution_ = wanted;
  }
  bool run(const Tensor& a, const Tensor& b, Tensor y, void* stream) const {
    if (!handle_ || !layout(a, b, y)) return false;
    const auto type = a.dtype() == DataType::kFloat16 ? rocblas_datatype_f16_r
                                                      : rocblas_datatype_bf16_r;
    if (type != dtype_ || handle_->owner != std::this_thread::get_id())
      return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != handle_->device)
      return false;
    const auto& api = Api::Get();
    if (api.rocblas_set_stream_(handle_->value,
                                reinterpret_cast<hipStream_t>(stream)) !=
        rocblas_status_success)
      throw std::runtime_error("setting small GEMM plan stream failed");
    const float alpha = 1, beta = 0;
    auto status = api.rocblas_gemm_ex_(
        handle_->value, rocblas_operation_none, rocblas_operation_none, 512,
        128, 512, &alpha, b.data(), dtype_, 512, a.data(), dtype_, 512, &beta,
        y.data(), dtype_, 512, y.data(), dtype_, 512, rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, solution_, 0);
    if (status != rocblas_status_success)
      throw std::runtime_error("executing small GEMM plan failed");
    return true;
  }
};
}  // namespace infini::ops::hygon_small_plan
#else
namespace infini::ops::hygon_small_plan {
struct Plan {
  Plan(const Tensor&, const Tensor&, const Tensor&) {}
  bool run(const Tensor&, const Tensor&, const Tensor&, void*) const {
    return false;
  }
};
}  // namespace infini::ops::hygon_small_plan
#endif
