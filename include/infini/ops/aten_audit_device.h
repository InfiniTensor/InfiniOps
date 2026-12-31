#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops {
// This is deliberately narrower than the ATen view mapping. Several
// accelerators share a dispatcher type, but only this backend is admitted.
// Reject a negative result before comparing the observed dispatcher device.
inline constexpr int audited_addmm_device(Device::Type backend) noexcept {
  // The wire value is c10::DeviceType::CUDA, not the InfiniRT ordinal.
  // Keep the public SDK framework-independent. The linked dispatcher test
  // checks the number against the target Torch headers.
  constexpr int cuda_dispatch_device = 1;
  return backend == Device::Type::kNvidia ? cuda_dispatch_device : -1;
}
} // namespace infini::ops
