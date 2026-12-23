#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <infini/ops/provider_sdk.h>
#include <stdexcept>

namespace infini::ops::nvidia_training {
struct Backend {
  using BFloat16 = __nv_bfloat16;
  using Stream = cudaStream_t;
  static constexpr auto device = Device::Type::kNvidia;
  static bool current(const Context &ctx) {
    int index = -1;
    return cudaGetDevice(&index) == cudaSuccess && index == ctx.device.index();
  }
  static void check_launch() {
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
} // namespace infini::ops::nvidia_training
