#include "../gpu/vision.h"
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
#include "../gpu/vision.inl"
#include "../gpu/attention.inl"
#define INFINIOPS_ATEN_INVERSE_ROWS
#include "../gpu/sequence.inl"
#include "../gpu/patch.inl"
