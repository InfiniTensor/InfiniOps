#pragma once

#include <cstddef>
#include <cstdint>

// These declarations cross the libstdc++ ABI boundary. Torch, InfiniRT,
// STL objects, and C++ exceptions stay on their respective sides.
extern "C" {
struct InfiniOpsAscendCapturePool;
enum InfiniOpsAscendTorchDType {
  kAscendTorchI8, kAscendTorchI16, kAscendTorchI32, kAscendTorchI64,
  kAscendTorchU8, kAscendTorchU16, kAscendTorchU32, kAscendTorchU64,
  kAscendTorchF16, kAscendTorchBf16, kAscendTorchF32, kAscendTorchF64
};

struct InfiniOpsAscendTorchView {
  void *data;
  const std::int64_t *shape;
  const std::int64_t *strides;
  std::size_t rank;
  InfiniOpsAscendTorchDType dtype;
};

struct InfiniOpsAscendPool2dAttributes {
  const std::int64_t *kernel;
  std::size_t kernel_size;
  const std::int64_t *stride;
  std::size_t stride_size;
  const std::int64_t *padding;
  std::size_t padding_size;
  const std::int64_t *dilation;
  std::size_t dilation_size;
  bool ceil_mode;
};

const char *infiniops_ascend_torch_error() noexcept;
InfiniOpsAscendCapturePool *infiniops_ascend_capture_pool_begin(int device, void *stream) noexcept;
int infiniops_ascend_capture_pool_end(InfiniOpsAscendCapturePool *) noexcept;
void infiniops_ascend_capture_pool_release(InfiniOpsAscendCapturePool *) noexcept;
int infiniops_ascend_torch_max_pool2d(InfiniOpsAscendTorchView input,
                                    InfiniOpsAscendTorchView output,
                                    InfiniOpsAscendPool2dAttributes attrs,
                                    int device, void *stream) noexcept;
}
