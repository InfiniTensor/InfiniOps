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
// Specialize the aligned SiLU launch in this DTK translation unit only.
// Keep the shared dispatcher's pointer, pitch and vector-width checks.
namespace infini::ops::aten_ops::gpu::gate_detail {
template<int Kind, bool Backward, int N>
void launch(int, int, int, int, const void *, const void *, const void *, void *, void *);
template<>
void launch<0, false, 4>(int, int, int, int, const void *, const void *, const void *, void *, void *);
template<>
void launch<0, true, 4>(int, int, int, int, const void *, const void *, const void *, void *, void *);
} // namespace infini::ops::aten_ops::gpu::gate_detail

#include "../gpu/gates.inl"

namespace infini::ops::aten_ops::gpu::gate_detail {
template<bool Backward>
void silu(int rows, int width, int gp, int up, const void *g, const void *u,
          const void *dy, void *y, void *dup) {
  // Four full wavefronts per block amortize dispatch on wide projections.
  const unsigned threads = width >= 8192 && rows >= 64 ? 256 : (width <= 256 ? 64 : 128);
  const dim3 grid((static_cast<unsigned>(width) + threads * 4 - 1) / (threads * 4),
                  rows < 65535 ? rows : 65535);
  gated<0, Backward, 4><<<grid, threads, 0, GPU_STREAM()>>>(
      rows, width, gp, up, static_cast<const Bits *>(g), static_cast<const Bits *>(u),
      static_cast<const Bits *>(dy), static_cast<Bits *>(y), static_cast<Bits *>(dup));
  GPU_CHECK();
}

template<>
void launch<0, false, 4>(int rows, int width, int gp, int up, const void *g, const void *u,
                         const void *dy, void *y, void *dup) {
  silu<false>(rows, width, gp, up, g, u, dy, y, dup);
}

template<>
void launch<0, true, 4>(int rows, int width, int gp, int up, const void *g, const void *u,
                        const void *dy, void *y, void *dup) {
  silu<true>(rows, width, gp, up, g, u, dy, y, dup);
}
} // namespace infini::ops::aten_ops::gpu::gate_detail
#include "../gpu/head.inl"
#include "rms_backward.h"
#define GPU_RMS_BACKWARD(a) dtk_rms::try_backward(a)
#include "../gpu/norms.inl"
#undef GPU_RMS_BACKWARD
#include "../gpu/scaled_adapter.inl"
