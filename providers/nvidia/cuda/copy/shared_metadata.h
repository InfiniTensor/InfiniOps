// This header may also be staged in a build-private legacy adapter.
#ifndef INFINIOPS_NVIDIA_COPY_SHARED_METADATA_H_
#define INFINIOPS_NVIDIA_COPY_SHARED_METADATA_H_

#include <stdexcept>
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
  static auto wait(Event event) { return cudaEventSynchronize(event); }
  static auto destroy(Event event) { return cudaEventDestroy(event); }
};

// Finish only the cold upload before publishing the resource. A pageable
// cudaMemcpy may return early, and a nonblocking stream (including capture)
// has no implicit dependency on that upload. No waits occur on hit or replay.
template <class Events> class INFINIOPS_INTERNAL Completion {
public:
  void finish() {
    if (Events::create(&event_) != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata event creation failed");
    if (Events::record(event_) != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata event recording failed");
    if (Events::wait(event_) != cudaSuccess)
      throw std::runtime_error("CudaCopy metadata event wait failed");
  }
  ~Completion() {
    if (event_ && Events::destroy(event_) != cudaSuccess)
      std::terminate();
  }

private:
  typename Events::Event event_ = nullptr;
};

struct Owner {
  CUcontext context = nullptr;
  unsigned long long identity = 0;

  static Owner current() {
    Owner result;
    if (cuCtxGetCurrent(&result.context) != CUDA_SUCCESS || !result.context ||
        cuCtxGetId(result.context, &result.identity) != CUDA_SUCCESS)
      throw std::runtime_error("NVIDIA Copy requires a current CUDA context");
    return result;
  }

  static Owner for_device(int ordinal) {
    const auto owner = current();
    CUdevice device;
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS || ordinal != device)
      throw std::invalid_argument("NVIDIA Copy requires its owning device");
    return owner;
  }

  static bool accepts(CUstream stream, CUcontext current) {
    CUcontext actual = nullptr;
    return current && (!stream || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD ||
                       (cuStreamGetCtx(stream, &actual) == CUDA_SUCCESS && actual == current));
  }

  void validate(CUstream stream) const {
    const auto now = current();
    if (context != now.context || identity != now.identity || !accepts(stream, now.context))
      throw std::invalid_argument("NVIDIA Copy context or stream does not belong to this plan");
  }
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
    Completion<Events>{}.finish();
  }
  ~Resource() {
    CUcontext current = nullptr;
    unsigned long long identity = 0;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        cuCtxGetId(owner_, &identity) != CUDA_SUCCESS || identity != identity_)
      std::terminate();
    const bool changed = current != owner_;
    if (changed && cuCtxPushCurrent(owner_) != CUDA_SUCCESS)
      std::terminate();
    buffer_.reset();
    if (changed) {
      CUcontext popped = nullptr;
      if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != owner_)
        std::terminate();
    }
  }
  std::byte *data() const { return data_; }

private:
  CUcontext owner_;
  unsigned long long identity_;
  std::unique_ptr<CudaDeviceBuffer<Backend>> buffer_;
  std::byte *data_ = nullptr;
};

template <class Backend, class Events = EventApi, bool Shared = true>
INFINIOPS_INTERNAL std::shared_ptr<Resource<Backend, Events>>
acquire(const std::vector<std::byte> &bytes) {
  const auto owner = Owner::current();
  const auto create = [&] {
    return std::make_shared<Resource<Backend, Events>>(bytes, owner.context, owner.identity);
  };
  if constexpr (!Shared)
    return create();
  using Key = std::pair<unsigned long long, std::vector<std::byte>>;
  static prepared_resources::WeakResourceCache<Key, Resource<Backend, Events>> index;
  return index.acquire(Key{owner.identity, bytes}, create);
}

template <class Backend, bool Shared> class DescriptorStorage {
public:
  std::byte *upload(const std::vector<std::byte> &bytes) {
    resource_ = acquire<Backend, EventApi, Shared>(bytes);
    return resource_->data();
  }

private:
  std::shared_ptr<Resource<Backend>> resource_;
};
} // namespace infini::ops::nvidia::copy_metadata
#endif
