#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <new>
#include <cstdio>
#include <stdexcept>

namespace infini::ops::nvidia {

// Allocation and stream affinity belong to the native context, not its ordinal.
// CUDA-compatible backends supply their own ownership policy.
class PlanMetadata {
public:
  static bool accepts(cudaStream_t stream) noexcept {
    CUcontext current = nullptr;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current && matches(current, stream);
  }

  static bool matches(CUcontext current, cudaStream_t stream) noexcept {
    CUcontext actual = nullptr;
    return (!stream || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD ||
            (cuStreamGetCtx(stream, &actual) == CUDA_SUCCESS && actual == current));
  }

  PlanMetadata() {
    if (cuCtxGetCurrent(&owner_) != CUDA_SUCCESS || !owner_ ||
        cuCtxGetId(owner_, &id_) != CUDA_SUCCESS)
      throw std::runtime_error("NVIDIA metadata requires a current context");
  }
  PlanMetadata(const PlanMetadata &) = delete;
  PlanMetadata &operator=(const PlanMetadata &) = delete;

  std::byte *Allocate(std::size_t bytes) {
    if (cudaMalloc(&ptr_, bytes) != cudaSuccess || !ptr_)
      throw std::bad_alloc();
    return static_cast<std::byte *>(ptr_);
  }

  // Pageable uploads can return before the DMA. Publish only once on the
  // cold path. Contiguous layouts allocate nothing and never wait here.
  void publish() const {
    if (ptr_ && cudaStreamSynchronize(nullptr) != cudaSuccess)
      throw std::runtime_error("NVIDIA metadata upload did not complete");
  }

  bool compatible(cudaStream_t stream) const noexcept {
    CUcontext current = nullptr;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == owner_ &&
           alive() && matches(current, stream);
  }

  void validate(cudaStream_t stream) const {
    if (!compatible(stream))
      throw std::invalid_argument("NVIDIA plan context or stream mismatch");
  }

  static void check_launch() {
    if (cudaPeekAtLastError() != cudaSuccess)
      throw std::runtime_error("NVIDIA kernel submission failed");
  }

  ~PlanMetadata() {
    if (!ptr_ || !alive()) return; // destroyed contexts have released their allocations
    CUcontext caller = nullptr;
    if (cuCtxGetCurrent(&caller) != CUDA_SUCCESS) return;
    if (owner_ != caller && cuCtxPushCurrent(owner_) != CUDA_SUCCESS) return;
    if (cudaFree(ptr_) != cudaSuccess)
      std::fputs("NVIDIA metadata release failed\n", stderr);
    if (owner_ != caller) {
      CUcontext popped = nullptr;
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != owner_)
        std::fputs("NVIDIA context restoration failed, retire worker\n", stderr);
    }
  }

private:
  bool alive() const noexcept {
    unsigned long long id = 0;
    return cuCtxGetId(owner_, &id) == CUDA_SUCCESS && id == id_;
  }
  CUcontext owner_ = nullptr;
  unsigned long long id_ = 0;
  void *ptr_ = nullptr;
};

} // namespace infini::ops::nvidia
