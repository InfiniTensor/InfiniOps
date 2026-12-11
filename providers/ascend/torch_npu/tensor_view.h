#pragma once

#include <ATen/ops/empty_strided.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace infini::ops::ascend::torch_npu {

inline c10_npu::NPUStream external_stream(int device, void *stream) {
  const auto index = static_cast<c10::DeviceIndex>(device);
  if (!stream)
    return c10_npu::getCurrentNPUStream(index);
  const char *queue = std::getenv("TASK_QUEUE_ENABLE");
  if (!queue || std::strcmp(queue, "0") != 0)
    throw std::runtime_error(
        "Ascend ATen external streams require TASK_QUEUE_ENABLE=0 before importing torch_npu. "
        "Its asynchronous host task queue does not preserve ordering with external runtime copies "
        "and graph capture.");
  return c10_npu::getStreamFromExternal(stream, index);
}

inline at::Tensor borrowed_view(void *data, at::IntArrayRef shape, at::IntArrayRef strides,
                               at::ScalarType dtype, int device) {
  const auto index = static_cast<c10::DeviceIndex>(device);
  const auto options = at::TensorOptions().dtype(dtype).device(c10::Device(c10::kPrivateUse1, index));
  for (const auto size : shape)
    if (size == 0)
      return at::empty_strided(shape, strides, options);
  return at_npu::native::from_blob(data, shape, strides, 0, options, options.device());
}
} // namespace infini::ops::ascend::torch_npu
