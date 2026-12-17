#ifndef INFINI_OPS_MARS_FLASH_ATTN_WORKSPACE_H_
#define INFINI_OPS_MARS_FLASH_ATTN_WORKSPACE_H_

#include <hcr/hc_runtime.h>

#include "native/cuda/mars/ops/flash_attn_common.h"

namespace infini::ops::mars_flash_attn {

inline void CheckRuntime(hcError_t status) {
  if (status != hcSuccess) {
    std::fprintf(stderr, "Mars FlashAttention runtime error: %d\n",
                 static_cast<int>(status));
    assert(false && "Mars FlashAttention runtime error");
    std::abort();
  }
}

// Keep the tensor device current through the stream-ordered workspace free.
class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    CheckRuntime(hcGetDevice(&previous_));
    if (previous_ != device) {
      CheckRuntime(hcSetDevice(device));
      changed_ = true;
    }
  }
  ~DeviceScope() {
    if (changed_) CheckRuntime(hcSetDevice(previous_));
  }

  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_;
  bool changed_ = false;
};

// Direct callers may provide neither a workspace nor a handle allocator.
class LseWorkspace {
 public:
  LseWorkspace(void* data, std::size_t available, std::size_t required,
               hcStream_t stream)
      : data_(data), stream_(stream), owned_(!data && !available) {
    if (owned_) {
      CheckRuntime(hcMallocAsync(&data_, required, stream_));
    } else if (!ValidWorkspace(data_, available, required)) {
      assert(false && "Invalid Mars FlashAttention LSE workspace");
      std::abort();
    }
  }

  ~LseWorkspace() {
    if (owned_) CheckRuntime(hcFreeAsync(data_, stream_));
  }

  LseWorkspace(const LseWorkspace&) = delete;
  LseWorkspace& operator=(const LseWorkspace&) = delete;

  void* data() const { return data_; }

 private:
  void* data_;
  hcStream_t stream_;
  bool owned_;
};

}  // namespace infini::ops::mars_flash_attn

#endif  // INFINI_OPS_MARS_FLASH_ATTN_WORKSPACE_H_
