#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include "i8_embedded_kernels.h"
namespace infini::ops::hygon_i8_gemm {
class AotPlan {
  CUmodule module_ = nullptr;
  CUfunction function_ = nullptr;
  int index_, device_ = -1;

 public:
  static int Select(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
                    const std::optional<Tensor>& bias) {
    if (bias ||
        (c.dtype() != DataType::kFloat16 && c.dtype() != DataType::kBFloat16))
      return -1;
    for (const auto& t : {c, a, as, b, bs})
      if (reinterpret_cast<uintptr_t>(t.data()) % 16) return -1;
    int j = -1;
    const auto m = a.size(0), k = a.size(1), n = c.size(1);
    if (m == 16 && n == 512 && k == 512)
      j = 0;
    else if (m == 128 && n == 512 && k == 512)
      j = 1;
    return j < 0 ? -1 : j + (c.dtype() == DataType::kBFloat16 ? 4 : 0);
  }
  explicit AotPlan(int index) : index_(index) {
    const unsigned char* images[] = {i8_kernel_0, i8_kernel_1, i8_kernel_2,
                                     i8_kernel_3, i8_kernel_4, i8_kernel_5,
                                     i8_kernel_6, i8_kernel_7};
    if (index < 0 || index >= 8 || cudaGetDevice(&device_) != cudaSuccess)
      throw std::runtime_error("Invalid INT8 AOT device");
    if (cuModuleLoadData(&module_, images[index]) != CUDA_SUCCESS)
      throw std::runtime_error("INT8 AOT module load failed");
    if (cuModuleGetFunction(&function_, module_, "staged_i8") != CUDA_SUCCESS) {
      cuModuleUnload(module_);
      module_ = nullptr;
      throw std::runtime_error("INT8 AOT entry missing");
    }
  }
  ~AotPlan() noexcept {
    if (!module_) return;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) return;
    if (current != device_ && cudaSetDevice(device_) != cudaSuccess) return;
    (void)cuModuleUnload(module_);
    if (current != device_) (void)cudaSetDevice(current);
  }
  bool matches(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
               const std::optional<Tensor>& bias) const {
    return Select(c, a, as, b, bs, bias) == index_;
  }
  void Run(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
           void* stream) const {
    void *x = a.data(), *w = b.data(), *xs = as.data(), *ws = bs.data(),
         *y = c.data(), *scratch = nullptr, *profile = nullptr;
    void* args[] = {&x, &w, &xs, &ws, &y, &scratch, &profile};
    const int grids[] = {32, 64, 64, 128};
    const int shared[] = {8192, 16384, 12288, 24576};
    const int slot = index_ % 4;
    if (cuLaunchKernel(function_, grids[slot], 1, 1,
                       slot == 0 ? 64 : (slot == 1 ? 128 : 256), 1, 1,
                       shared[slot], reinterpret_cast<CUstream>(stream), args,
                       nullptr) != CUDA_SUCCESS)
      throw std::runtime_error("INT8 AOT launch failed");
  }
};
}  // namespace infini::ops::hygon_i8_gemm
