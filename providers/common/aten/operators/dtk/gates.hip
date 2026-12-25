#include "../gpu/gates.h"
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <stdexcept>

namespace {
void check_launch() {
  auto result = hipGetLastError();
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}
} // namespace

#define GPU_STREAM() c10::hip::getCurrentHIPStream().stream()
#define GPU_CHECK() check_launch()
#include "../gpu/gates.inl"
#include "../gpu/head.inl"
#include "../gpu/norms.inl"
#include "../gpu/scaled_adapter.inl"
