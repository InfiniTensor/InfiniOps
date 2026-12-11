#include "backend.h"
#include "tensor_view.h"

#include <ATen/ops/max_pool2d.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace allocator = c10_npu::NPUCachingAllocator;
using infini::ops::ascend::torch_npu::borrowed_view;
using infini::ops::ascend::torch_npu::external_stream;

namespace {
thread_local char failure[512]{};

template <class Execute>
int invoke(Execute execute) noexcept {
  try {
    execute();
    return 0;
  } catch (const std::exception &error) {
    std::snprintf(failure, sizeof(failure), "%s", error.what());
  } catch (...) {
    std::snprintf(failure, sizeof(failure), "%s", "unknown Torch NPU error");
  }
  return 1;
}

void initialize_allocator() {
  static std::mutex mutex;
  const std::lock_guard<std::mutex> lock(mutex);
  if (allocator::get()->initialized())
    return;
  std::uint32_t count = 0;
  const auto status = aclrtGetDeviceCount(&count);
  if (status != ACL_ERROR_NONE)
    throw std::runtime_error("aclrtGetDeviceCount for graph capture failed: " + std::to_string(status));
  allocator::get()->init(static_cast<int>(count));
}

at::ScalarType scalar_type(InfiniOpsAscendTorchDType dtype) {
  switch (dtype) {
  case kAscendTorchI8: return at::kChar;
  case kAscendTorchI16: return at::kShort;
  case kAscendTorchI32: return at::kInt;
  case kAscendTorchI64: return at::kLong;
  case kAscendTorchU8: return at::kByte;
  case kAscendTorchU16: return at::ScalarType::UInt16;
  case kAscendTorchU32: return at::ScalarType::UInt32;
  case kAscendTorchU64: return at::ScalarType::UInt64;
  case kAscendTorchF16: return at::kHalf;
  case kAscendTorchBf16: return at::kBFloat16;
  case kAscendTorchF32: return at::kFloat;
  case kAscendTorchF64: return at::kDouble;
  }
  throw std::invalid_argument("unsupported Torch NPU scalar type");
}

at::Tensor view(InfiniOpsAscendTorchView tensor, int device) {
  return borrowed_view(tensor.data, {tensor.shape, tensor.rank}, {tensor.strides, tensor.rank},
                       scalar_type(tensor.dtype), device);
}
} // namespace

struct InfiniOpsAscendCapturePool {
  c10::DeviceIndex device;
  c10_npu::MemPool pool{nullptr, false};
  bool active = false;

  explicit InfiniOpsAscendCapturePool(int index)
      : device(static_cast<c10::DeviceIndex>(index)) {}
};

const char *infiniops_ascend_torch_error() noexcept { return failure; }

InfiniOpsAscendCapturePool *infiniops_ascend_capture_pool_begin(int device, void *stream) noexcept {
  std::unique_ptr<InfiniOpsAscendCapturePool> pool;
  const int result = invoke([&] {
    if (!stream)
      throw std::invalid_argument("Ascend graph capture requires an explicit runtime stream");
    const c10_npu::NPUStreamGuard guard(external_stream(device, stream));
    initialize_allocator();
    pool = std::make_unique<InfiniOpsAscendCapturePool>(device);
    allocator::beginAllocateToPool(pool->device, pool->pool.id(),
                                   [stream](void *candidate) { return candidate == stream; });
    pool->active = true;
  });
  return result == 0 ? pool.release() : nullptr;
}

int infiniops_ascend_capture_pool_end(InfiniOpsAscendCapturePool *pool) noexcept {
  return invoke([&] {
    if (pool->active) {
      allocator::endAllocateToPool(pool->device, pool->pool.id());
      pool->active = false;
    }
  });
}

void infiniops_ascend_capture_pool_release(InfiniOpsAscendCapturePool *pool) noexcept {
  // Retain the pool if redirection could still be active.
  if (infiniops_ascend_capture_pool_end(pool) != 0) {
    std::fprintf(stderr, "InfiniOps capture pool cleanup failed: %s\n", failure);
    return;
  }
  if (invoke([&] { allocator::releasePool(pool->device, pool->pool.id()); }) != 0) {
    std::fprintf(stderr, "InfiniOps capture pool cleanup failed: %s\n", failure);
    return;
  }
  delete pool;
}

int infiniops_ascend_torch_max_pool2d(InfiniOpsAscendTorchView input,
                                    InfiniOpsAscendTorchView output,
                                    InfiniOpsAscendPool2dAttributes attrs,
                                    int device, void *stream) noexcept {
  return invoke([&] {
    const c10_npu::NPUStreamGuard guard(external_stream(device, stream));
    auto source = view(input, device);
    auto destination = view(output, device);
    // Torch NPU owns the packed internal mask. Only the values leave the pool.
    destination.copy_(at::max_pool2d(source, {attrs.kernel, attrs.kernel_size},
                                    {attrs.stride, attrs.stride_size},
                                    {attrs.padding, attrs.padding_size},
                                    {attrs.dilation, attrs.dilation_size}, attrs.ceil_mode));
  });
}
