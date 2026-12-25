#include "lora.h"
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include "../gpu/bfloat16.h"
#include <cstring>
#include <stdexcept>

namespace infini::ops::aten_ops::dtk {
namespace {
using gpu::Bits;
using gpu::narrow;
using gpu::widen;
using Bf4 = short __attribute__((ext_vector_type(4)));
using Fp4 = float __attribute__((ext_vector_type(4)));

bool supports_mmac(int device) {
  static thread_local int previous = -1;
  static thread_local bool supported = false;
  if (device != previous) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess) return false;
    supported = std::strncmp(props.gcnArchName, "gfx936", 6) == 0;
    previous = device;
  }
  return supported;
}

// A wave computes 16 tokens by 16 channels. The first two lane groups
// carry k=0..7 in order and the last two supply zeros. Keep every lane
// active across MMAC, including partial tiles, to match the device GEMM.
__global__ void update(const Bf4 *z, const Bf4 *b, Bits *base,
                       int rows, int width, float scale) {
#if defined(__gfx936__)
  const int lane = threadIdx.x % 64, offset = lane % 16, group = lane / 16;
  const int col = blockIdx.x * 64 + threadIdx.x / 64 * 16 + offset;
  const int start = blockIdx.y * 16;
  Bf4 left{}, right{};
  if (group < 2) {
    right = b[2 * col + group];
    if (start + offset < rows) left = z[2 * (start + offset) + group];
  }
  const Fp4 value = __builtin_amdgcn_mmac_f32_16x16x16bf16(right, left, Fp4{});
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = start + group + 4 * i;
    if (row < rows) {
      const int index = row * width + col;
      const Bits delta = narrow(scale * widen(narrow(value[i])));
      base[index] = narrow(widen(base[index]) + widen(delta));
    }
  }
#endif
  return;
}
} // namespace

bool add_rank8(const void *z, const void *b, void *base, int rows, int width, float scale) {
  if (rows < 1 || rows > 1024 || width < 64 || width > 8192 || width % 64) return false;
  auto stream = c10::hip::getCurrentHIPStream();
  if (!supports_mmac(stream.device_index())) return false;
  const dim3 tiles(width / 64, (rows + 15) / 16);
  update<<<tiles, 256, 0, stream.stream()>>>(static_cast<const Bf4 *>(z), static_cast<const Bf4 *>(b),
                                           static_cast<Bits *>(base), rows, width, scale);
  const auto status = hipGetLastError();
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
  return true;
}
} // namespace infini::ops::aten_ops::dtk
