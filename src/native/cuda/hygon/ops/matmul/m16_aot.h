#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstring>

#include "m16_embedded.h"
namespace infini::ops::hygon_m16_plan {
class Plan {
  CUmodule module_ = nullptr;
  CUfunction function_ = nullptr;
  int device_ = -1;
  bool bf16_ = false;
  static bool apart(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<uintptr_t>(a.data()),
               y = reinterpret_cast<uintptr_t>(b.data());
    return x <= y ? y - x >= a.numel() * 2 : x - y >= b.numel() * 2;
  }

 public:
  static bool layout(const Tensor& a, const Tensor& b, const Tensor& y) {
    return a.ndim() == 2 && b.ndim() == 2 && y.ndim() == 2 &&
           a.shape() == Tensor::Shape{16, 512} &&
           b.shape() == Tensor::Shape{512, 512} &&
           y.shape() == Tensor::Shape{16, 512} &&
           (a.dtype() == DataType::kFloat16 ||
            a.dtype() == DataType::kBFloat16) &&
           b.dtype() == a.dtype() && y.dtype() == a.dtype() &&
           a.device() == b.device() && a.device() == y.device() &&
           a.stride(0) == 512 && a.stride(1) == 1 && b.stride(0) == 512 &&
           b.stride(1) == 1 && y.stride(0) == 512 && y.stride(1) == 1 &&
           reinterpret_cast<uintptr_t>(a.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(b.data()) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(y.data()) % 16 == 0 && apart(a, y) &&
           apart(b, y);
  }
  Plan(const Tensor& a, const Tensor& b, Tensor y) {
    if (!layout(a, b, y)) return;
    bf16_ = a.dtype() == DataType::kBFloat16;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device_) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device_) != cudaSuccess ||
        !std::strstr(prop.name, "gfx936"))
      return;
    // Initialized while constructing the recorded call, before capture starts.
    if (cuModuleLoadData(&module_, bf16_ ? m16_bf16_kernel : m16_f16_kernel) !=
        CUDA_SUCCESS)
      throw std::runtime_error("M16 module load failed");
    if (cuModuleGetFunction(&function_, module_, "mm_acc") != CUDA_SUCCESS) {
      cuModuleUnload(module_);
      module_ = nullptr;
      throw std::runtime_error("M16 kernel entry missing");
    }
  }
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  ~Plan() noexcept {
    if (!module_) return;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) return;
    if (current != device_ && cudaSetDevice(device_) != cudaSuccess) return;
    (void)cuModuleUnload(module_);
    if (current != device_) (void)cudaSetDevice(current);
  }
  bool run(const Tensor& a, const Tensor& b, Tensor y, void* stream) const {
    if (!module_ || !layout(a, b, y) ||
        (a.dtype() == DataType::kBFloat16) != bf16_)
      return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device_)
      return false;
    const void *x = a.data(), *w = b.data();
    void *out = y.data(), *scratch = nullptr, *profile = nullptr;
    void* args[] = {&x, &w, &out, &scratch, &profile};
    if (cuLaunchKernel(function_, 32, 1, 1, 64, 1, 1, 16384,
                       reinterpret_cast<CUstream>(stream), args,
                       nullptr) != CUDA_SUCCESS)
      throw std::runtime_error("M16 kernel launch failed");
    return true;
  }
};
}  // namespace infini::ops::hygon_m16_plan
