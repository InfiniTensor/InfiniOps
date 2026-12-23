#pragma once

#include "../../../common/checked_create.h"
#include <infini/ops/runtime.h>
#include <cuda.h>
#include <cudnn.h>

#include "convolution_algorithms.h"

#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace infini::ops::nvidia::cudnn {

inline void check(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cudnnGetErrorString(status));
}

inline void cleanup_status(const char *operation, int status) noexcept {
  if (status)
    std::fprintf(stderr, "InfiniOps cuDNN %s failed (%d)\n", operation, status);
}

inline CUcontext current_context(const Context &context) {
  CUcontext current{}, stream_context{};
  CUdevice ordinal{};
  if (context.device.type() != Device::Type::kNvidia || !context.stream ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&ordinal) != CUDA_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index() ||
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != current)
    return nullptr;
  return current;
}

// The worker owns one handle per retained primary context. Plans also retain
// it, so asynchronous completion may outlive the worker's TLS map.
class Handle {
 public:
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  static std::shared_ptr<Handle> acquire(CUcontext context, CUdevice ordinal) {
    static thread_local std::map<CUdevice, std::shared_ptr<Handle>> owners;
    if (const auto found = owners.find(ordinal); found != owners.end()) {
      if (found->second->context_ != context)
        throw std::invalid_argument("cuDNN requires the owning primary context");
      return found->second;
    }
    auto owner = std::shared_ptr<Handle>(new Handle(context, ordinal));
    owners.emplace(ordinal, owner);
    return owner;
  }

  ~Handle() noexcept {
    const auto pushed = cuCtxPushCurrent(context_);
    cleanup_status("selecting context", pushed);
    if (pushed == CUDA_SUCCESS) {
      cleanup_status("destroying handle", cudnnDestroy(value_));
      CUcontext popped{};
      cleanup_status("restoring context", cuCtxPopCurrent(&popped));
    }
    cleanup_status("releasing primary context", cuDevicePrimaryCtxRelease(ordinal_));
  }

  cudnnHandle_t get(CUcontext context) const {
    if (context != context_ || worker_ != std::this_thread::get_id())
      throw std::invalid_argument("cuDNN Plan requires its original CUDA context and worker");
    return value_;
  }

  ForwardAlgorithms &forward_algorithms(CUcontext context) {
    (void)get(context); // Preserve the same context and worker validation.
    return forward_algorithms_;
  }

 private:
  Handle(CUcontext current, CUdevice ordinal)
      : ordinal_(ordinal), worker_(std::this_thread::get_id()) {
    if (cuDevicePrimaryCtxRetain(&context_, ordinal_) != CUDA_SUCCESS)
      throw std::runtime_error("cuDNN could not retain the primary context");
    try {
      if (context_ != current)
        throw std::invalid_argument("cuDNN requires the primary context");
      provider_detail::checked_create(value_, cudnnCreate, check, "create cuDNN handle");
    } catch (...) {
      cleanup_status("releasing primary context", cuDevicePrimaryCtxRelease(ordinal_));
      throw;
    }
  }

  CUdevice ordinal_;
  std::thread::id worker_;
  CUcontext context_{};
  cudnnHandle_t value_{};
  ForwardAlgorithms forward_algorithms_;
};

template <class T, auto Create, auto Destroy> class Descriptor {
 public:
  Descriptor() {
    provider_detail::checked_create(value_, Create, check, "create cuDNN descriptor");
  }
  ~Descriptor() noexcept { cleanup_status("destroying descriptor", Destroy(value_)); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  T get() const noexcept { return value_; }

 private:
  T value_{};
};

using TensorDescriptor = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                                    cudnnDestroyTensorDescriptor>;
} // namespace infini::ops::nvidia::cudnn
