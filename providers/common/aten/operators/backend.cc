#include "kernel.h"
#include "../tensor_view.h"
#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/util/SmallVector.h>
#ifdef INFINIOPS_ATEN_NPU_VIEWS
#include <torch_npu/csrc/aten/common/from_blob.h>
#endif

namespace infini::ops::aten_ops {
Device::Type backend() { return Device::Type::INFINIOPS_ATEN_BACKEND; }

static c10::DeviceType torch_device() {
  switch (backend()) {
    case Device::Type::kCpu: return c10::DeviceType::CPU;
    case Device::Type::kCambricon:
    case Device::Type::kAscend: return c10::DeviceType::PrivateUse1;
    default: return c10::DeviceType::CUDA;
  }
}

Support check_context(const Context &ctx) {
  if (ctx.device.type() != backend() || ctx.stream)
    return Support::No("ATen operators require the configured backend and its current stream");
  if (backend() != Device::Type::kCpu) {
    if (!c10::impl::hasDeviceGuardImpl(torch_device()) ||
        c10::impl::VirtualGuardImpl(torch_device()).getDevice().index() != ctx.device.index())
      return Support::No("ATen operators require the active device");
  }
  return Support::Yes();
}

at::Tensor view(const Tensor &t) {
  auto index = backend() == Device::Type::kCpu ? -1 : t.device().index();
  auto device = c10::Device(torch_device(), static_cast<c10::DeviceIndex>(index));
  auto type = t.dtype() == DataType::kBool ? at::kBool : aten::scalar_type(t.dtype());
  auto options = at::TensorOptions().device(device).dtype(type);
  // The execution context and InfiniRT view already identify the device.
  // Specifying it explicitly avoids a synchronous pointer query per input.
  c10::SmallVector<int64_t, 6> sizes(t.shape().begin(), t.shape().end());
  c10::SmallVector<int64_t, 6> steps(t.strides().begin(), t.strides().end());
  if (!t.numel()) return at::empty_strided(sizes, steps, options);
#ifdef INFINIOPS_ATEN_NPU_VIEWS
  return at_npu::native::from_blob(const_cast<void *>(t.data()), sizes, steps, 0, options, device);
#else
  return at::for_blob(const_cast<void *>(t.data()), sizes)
      .strides(at::IntArrayRef(steps)).options(options).target_device(device).make_tensor();
#endif
}
} // namespace infini::ops::aten_ops
