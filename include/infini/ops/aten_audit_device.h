#pragma once

// Optional consumer-side check. No Torch dependency in the core SDK.
#if __has_include(<c10/core/DeviceType.h>)
#include <infini/ops/runtime.h>
#include <c10/core/DeviceType.h>

namespace infini::ops {
// This is deliberately narrower than the ATen view mapping. Several
// accelerators share a dispatcher type, but only this backend is admitted.
// Reject a negative result before comparing the observed dispatcher device.
inline constexpr int audited_addmm_device(Device::Type backend) noexcept {
  return backend == Device::Type::kNvidia
             ? static_cast<int>(c10::DeviceType::CUDA)
             : -1;
}
} // namespace infini::ops
#endif
