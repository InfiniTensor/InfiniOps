#include "saturation.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::hygon::gelu_backward {
namespace {
using BF16 = __nv_bfloat16;
// Same BF16 magnitude partition as the native DTK GELU provider. At
// |x| <= 2^-26 the FP32 derivative rounds to 0.5. Finite |x| >= 16
// saturates before squaring can overflow. Retain each signed NaN and Inf.
constexpr unsigned tiny = 0x3280, saturated = 0x4180, infinity = 0x7f80;
constexpr unsigned per_sign = table_size / 2, special = per_sign - 128;
static_assert(saturated - tiny < special);

__global__ void initialize(float *codes, float *ones) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned slot = i % per_sign;
  const unsigned bits = ((i / per_sign) << 15) |
                        (slot >= special ? infinity + slot - special : tiny + slot);
  codes[i] = __uint_as_float(bits << 16);
  ones[i] = 1.f;
}

__global__ void apply(const float *__restrict__ table, const BF16 *grad,
                      const BF16 *input, BF16 *__restrict__ out, unsigned n) {
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= n) return;
  alignas(16) unsigned short bits[8];
  alignas(16) BF16 dy[8];
  __builtin_memcpy(bits, __builtin_assume_aligned(input + i, 16), 16);
  __builtin_memcpy(dy, __builtin_assume_aligned(grad + i, 16), 16);
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const unsigned mag = bits[j] & 0x7fff;
    const unsigned key = mag >= infinity ? special + mag - infinity
                                         : min(max(mag, tiny), saturated) - tiny;
    dy[j] = BF16(float(dy[j]) * table[(bits[j] >> 15) * per_sign + key]);
  }
  __builtin_memcpy(__builtin_assume_aligned(out + i, 16), dy, 16);
}

void check_launch() {
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// DTK Torch 2.9 returns NaN when a finite input's FP32 square overflows.
// Preserve NaNs and infinities, including 0 * infinite upstream gradients.
template <class T>
__global__ void repair(const T *grad, const T *input, T *out, unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = float(input[i]);
  if (isfinite(x) && fabsf(x) >= 0x1p64f)
    out[i] = T(float(grad[i]) * (x > 0 ? 1.f : 0.f));
}
} // namespace

void prepare_codes(void *stream, float *codes, float *ones) {
  initialize<<<table_size / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(codes, ones);
  check_launch();
}

void multiply_derivatives(void *stream, const float *table, const void *grad,
                          const void *input, void *out, unsigned n) {
  apply<<<(n + 2047) / 2048, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      table, static_cast<const BF16 *>(grad), static_cast<const BF16 *>(input),
      static_cast<BF16 *>(out), n);
  check_launch();
}

void repair_saturation(void *stream, const void *grad, const void *input, void *out,
                       unsigned n, bool bf16) {
  constexpr unsigned threads = 256;
  const unsigned blocks = (n + threads - 1) / threads;
  auto launch = [&](auto *dst) {
    using T = std::remove_pointer_t<decltype(dst)>;
    repair<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T *>(grad), static_cast<const T *>(input), dst, n);
  };
  if (bf16) launch(static_cast<__nv_bfloat16 *>(out));
  else launch(static_cast<float *>(out));
  check_launch();
}
} // namespace infini::ops::hygon::gelu_backward
