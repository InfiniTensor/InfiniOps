#include "kernel.h"
#include <infini/rt/extensions.h>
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

#ifdef INFINIOPS_ATEN_HIP_STREAM
bool owns_hip_stream(void *stream, c10::DeviceIndex index);
#endif

Support check_context(const Context &ctx) {
  if (ctx.device.type() != backend())
    return Support::No("ATen operators require the configured backend");
  if (backend() != Device::Type::kCpu) {
    if (!c10::impl::hasDeviceGuardImpl(torch_device()) ||
        c10::impl::VirtualGuardImpl(torch_device()).getDevice().index() != ctx.device.index())
      return Support::No("ATen operators require the active device");
  }
  if (ctx.stream) {
    namespace runtime = infini::rt::runtime;
    if (backend() == Device::Type::kCpu || rt::runtime_device_type() != backend())
      return Support::No("external streams require the active InfiniRT accelerator");
#ifdef INFINIOPS_ATEN_HIP_STREAM
    // The DTK CUDA compatibility driver can lack a usable stream context
    // query. Validate the borrowed HIP handle directly in that build.
    if (!owns_hip_stream(ctx.stream, ctx.device.index()))
      return Support::No("incompatible HIP stream or device");
#else
    const auto stream = static_cast<runtime::Stream>(ctx.stream);
    const auto owner = runtime::CurrentGraphContext(stream);
    if (!owner.valid() || owner.device != ctx.device)
      return Support::No("incompatible InfiniRT stream or context");
    // Some SDKs can identify only the current context. On those platforms
    // the caller must guarantee ownership of the borrowed native stream.
    if (owner.scope == runtime::GraphContext::Scope::Current &&
        runtime::GetExtensionCapabilities().stream_id) {
      unsigned long long id{};
      if (runtime::StreamGetId(stream, &id) != runtime::kSuccess)
        return Support::No("invalid InfiniRT stream handle");
    }
#endif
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
