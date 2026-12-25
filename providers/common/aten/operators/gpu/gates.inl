#pragma once
#include "bfloat16.h"
#include <cstdint>
#include <cmath>

namespace infini::ops::aten_ops::gpu {
namespace gate_detail {

template<int N> struct alignas(2 * N) Pack {
  Bits value[N];
};

// Each thread owns a contiguous group of columns. The input pitches are
// expressed in BF16 elements, including for interleaved Q/gate head slices.
template<int Kind, bool Backward, int N>
__global__ void gated(int rows, int width, int gate_pitch, int up_pitch,
                      const Bits *gate, const Bits *up, const Bits *dy,
                      Bits *__restrict__ out, Bits *__restrict__ dup) {
  using P = Pack<N>;
  const unsigned col = (blockIdx.x * blockDim.x + threadIdx.x) * N;
  if (col >= static_cast<unsigned>(width)) return;
  for (unsigned row = blockIdx.y; row < static_cast<unsigned>(rows); row += gridDim.y) {
    const auto offset = static_cast<std::int64_t>(row) * width + col;
    const auto g = *reinterpret_cast<const P *>(gate + static_cast<std::int64_t>(row) * gate_pitch + col);
    const auto u = *reinterpret_cast<const P *>(up + static_cast<std::int64_t>(row) * up_pitch + col);
    P d, y, du;
    if constexpr (Backward) d = *reinterpret_cast<const P *>(dy + offset);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const float x = widen(g.value[i]);
      const float other = widen(u.value[i]);
      float act, slope;
      if constexpr (Kind == 1) {
        constexpr float k = 0.7978845608028654f, c = 0.044715f;
        const float xx = x * x;
        const float t = tanhf(k * (x + c * (xx * x)));
        act = (0.5f * x) * (1.f + t);
        if constexpr (Backward) {
          slope = 0.5f * (1.f + t) + (0.5f * x) * (1.f - t * t) * (k * (1.f + 3.f * c * xx));
        }
      } else {
        const float z = 1.f + __expf(-x);
        const float s = 1.f / z;
        if constexpr (Kind == 0) {
          act = x / z;
          if constexpr (Backward) slope = s * (1.f + x * (1.f - s));
        } else {
          act = s;
        }
      }
      // The activation and the upstream product are independent BF16
      // rounding points. Sigmoid backward consumes the rounded sigmoid.
      const float a = widen(narrow(act));
      if constexpr (Backward) {
        const float grad = widen(d.value[i]);
        const float da = widen(narrow(grad * other));
        if constexpr (Kind == 2) slope = a * (1.f - a);
        y.value[i] = narrow(da * slope);
        du.value[i] = narrow(grad * a);
      } else {
        y.value[i] = narrow(other * a);
      }
    }
    *reinterpret_cast<P *>(out + offset) = y;
    if constexpr (Backward) *reinterpret_cast<P *>(dup + offset) = du;
  }
}

template<int Kind, bool Backward, int N>
void launch(int rows, int width, int gate_pitch, int up_pitch,
            const void *g, const void *u, const void *dy, void *y, void *dup) {
  const unsigned threads = width <= 64 * N ? 64 : 128;
  const dim3 grid((static_cast<unsigned>(width) + threads * N - 1) / (threads * N),
                  rows < 65535 ? rows : 65535);
  gated<Kind, Backward, N><<<grid, threads, 0, GPU_STREAM()>>>(
      rows, width, gate_pitch, up_pitch, static_cast<const Bits *>(g),
      static_cast<const Bits *>(u), static_cast<const Bits *>(dy),
      static_cast<Bits *>(y), static_cast<Bits *>(dup));
  GPU_CHECK();
}

template<int Kind, bool Backward>
void dispatch(int rows, int width, int gate_pitch, int up_pitch,
              const void *g, const void *u, const void *dy, void *y, void *dup) {
  const auto addresses = reinterpret_cast<std::uintptr_t>(g) | reinterpret_cast<std::uintptr_t>(u) |
                         reinterpret_cast<std::uintptr_t>(dy) | reinterpret_cast<std::uintptr_t>(y) |
                         reinterpret_cast<std::uintptr_t>(dup);
  if (!(addresses & 7u) && !((width | gate_pitch | up_pitch) & 3))
    launch<Kind, Backward, 4>(rows, width, gate_pitch, up_pitch, g, u, dy, y, dup);
  else
    launch<Kind, Backward, 1>(rows, width, gate_pitch, up_pitch, g, u, dy, y, dup);
}

template<int Kind>
void apply(int rows, int width, int gate_pitch, int up_pitch,
           const void *g, const void *u, const void *dy, void *y, void *dup) {
  if (dy) dispatch<Kind, true>(rows, width, gate_pitch, up_pitch, g, u, dy, y, dup);
  else dispatch<Kind, false>(rows, width, gate_pitch, up_pitch, g, u, dy, y, dup);
}
} // namespace gate_detail

void gate(int kind, int rows, int width, int gate_pitch, int up_pitch,
          const void *gate, const void *up, const void *dy, void *y, void *dup) {
  if (rows <= 0 || width <= 0) return;
  if (kind == 0) gate_detail::apply<0>(rows, width, gate_pitch, up_pitch, gate, up, dy, y, dup);
  else if (kind == 1) gate_detail::apply<1>(rows, width, gate_pitch, up_pitch, gate, up, dy, y, dup);
  else gate_detail::apply<2>(rows, width, gate_pitch, up_pitch, gate, up, dy, y, dup);
}
} // namespace infini::ops::aten_ops::gpu
