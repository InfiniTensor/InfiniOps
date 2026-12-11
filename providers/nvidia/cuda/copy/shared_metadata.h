#pragma once

#include <atomic>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <exception>
#include <infini/ops/export.h>
#include <memory>
#include <utility>
#include <vector>

#include "common/weak_resource_cache.h"
#include "native/cuda/device_buffer.h"

namespace infini::ops::nvidia::copy_metadata {

struct EventApi {
  using Event = cudaEvent_t;
  static auto create(Event *event) {
    return cudaEventCreateWithFlags(event, cudaEventDisableTiming);
  }
  static auto record(Event event) { return cudaEventRecord(event, nullptr); }
  static auto query(Event event) { return cudaEventQuery(event); }
  static auto destroy(Event event) { return cudaEventDestroy(event); }
};
template <class Events> class INFINIOPS_INTERNAL Completion {
public:
  void record() {
    if (Events::create(&event_) != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata event creation failed");
    if (Events::record(event_) != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata event recording failed");
  }
  ~Completion() {
    if (event_ && Events::destroy(event_) != cudaSuccess)
      std::terminate();
  }
  bool ready() const {
    if (complete_.load(std::memory_order_acquire))
      return true;
    const auto status = Events::query(event_);
    if (status == cudaErrorNotReady)
      return false;
    if (status != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata readiness query failed");
    complete_.store(true, std::memory_order_release);
    return true;
  }

private:
  typename Events::Event event_ = nullptr;
  mutable std::atomic<bool> complete_{false};
};

// Only immutable shape/stride bytes are shared. Tensor addresses, stream,
// workspace, Config, Handle and native operator objects remain independent.
template <class Backend, class Events = EventApi>
class INFINIOPS_INTERNAL Resource {
public:
  Resource(const std::vector<std::byte> &bytes, CUcontext owner,
           unsigned long long identity)
      : owner_(owner), identity_(identity),
        buffer_(std::make_unique<CudaDeviceBuffer<Backend>>()) {
    data_ = buffer_->Allocate(bytes.size());
    if (Backend::Memcpy(data_, bytes.data(), bytes.size(),
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaCopy metadata copy failed");
    if (owner_) {
      // A pageable H2D cudaMemcpy can return before device DMA completes.
      // Record completion on the same default stream. Reuse only queries it;
      // preparation and execution introduce no device/stream/event waits.
      completion_ = std::make_unique<Completion<Events>>();
      completion_->record();
    }
  }
  ~Resource() {
    if (!owner_)
      return; // Unidentifiable preparation keeps the original buffer protocol.
    CUcontext current = nullptr;
    unsigned long long identity = 0;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        cuCtxGetId(owner_, &identity) != CUDA_SUCCESS || identity != identity_)
      std::terminate();
    const bool changed = current != owner_;
    if (changed && cuCtxPushCurrent(owner_) != CUDA_SUCCESS)
      std::terminate();
    completion_.reset();
    buffer_.reset();
    if (changed) {
      CUcontext popped = nullptr;
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != owner_)
        std::terminate();
    }
  }
  std::byte *data() const { return data_; }
  bool ready_for_reuse() const { return completion_ && completion_->ready(); }

private:
  CUcontext owner_;
  unsigned long long identity_;
  std::unique_ptr<CudaDeviceBuffer<Backend>> buffer_;
  std::unique_ptr<Completion<Events>> completion_;
  std::byte *data_ = nullptr;
};

template <class Backend, class Events = EventApi>
INFINIOPS_INTERNAL std::shared_ptr<Resource<Backend, Events>>
acquire(const std::vector<std::byte> &bytes) {
  CUcontext context = nullptr;
  unsigned long long identity = 0;
  // cuCtxGetId identifies a context for the life of this CUDA process. A
  // device ordinal or a reused context pointer alone is not a valid key.
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
      cuCtxGetId(context, &identity) != CUDA_SUCCESS)
    return std::make_shared<Resource<Backend, Events>>(bytes, nullptr, 0);
  using Key = std::pair<unsigned long long, std::vector<std::byte>>;
  static prepared_resources::WeakResourceCache<Key, Resource<Backend, Events>>
      index;
  return index.acquire(
      Key{identity, bytes},
      [&] {
        return std::make_shared<Resource<Backend, Events>>(bytes, context,
                                                           identity);
      },
      [](const auto &resource) { return resource.ready_for_reuse(); });
}

template <class Backend, bool Shared> class DescriptorStorage;

template <class Backend> class DescriptorStorage<Backend, true> {
public:
  std::byte *upload(const std::vector<std::byte> &bytes) {
    resource_ = acquire<Backend>(bytes);
    return resource_->data();
  }

private:
  std::shared_ptr<Resource<Backend>> resource_;
};

template <class Backend> class DescriptorStorage<Backend, false> {
public:
  std::byte *upload(const std::vector<std::byte> &bytes) {
    auto *data = buffer_.Allocate(bytes.size());
    if (Backend::Memcpy(data, bytes.data(), bytes.size(),
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaCopy metadata copy failed");
    return data;
  }

private:
  CudaDeviceBuffer<Backend> buffer_;
};
} // namespace infini::ops::nvidia::copy_metadata
