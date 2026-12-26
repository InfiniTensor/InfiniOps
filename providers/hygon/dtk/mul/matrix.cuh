#pragma once

#include "native/cuda/ops/mul/kernel.cuh"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;

// One full linear operand, paired with either a contiguous suffix repeated
// across the leading axes or one coefficient per contiguous row.
enum class Pattern { Generic, Dense, Scalar, Repeat, Rows, SplitRows, Transposed };

struct LinearLayout {
  Pattern pattern = Pattern::Generic;
  bool left = false;
  unsigned width = 0;
  unsigned channels = 0, heads = 0;

  // Below this size the generic submission is already launch-bound.
  static LinearLayout prepare(const Tensor &x, const Tensor &y, const Tensor &out) {
    if (!out.IsContiguous() || out.numel() <= 4096 ||
        out.numel() > std::numeric_limits<unsigned>::max())
      return {};
    const auto full = [&](const Tensor &t) {
      return t.IsContiguous() && t.numel() == out.numel();
    };
    const bool left = !full(x);
    if (left && !full(y)) {
      // Physical [tokens, heads, channels] viewed as [1, heads, tokens, channels].
      // The other operand is a dense [1, 1, tokens, channels] table.
      if (out.ndim() != 4 || out.size(0) != 1) return {};
      const unsigned h = out.size(1), s = out.size(2), d = out.size(3);
      const bool table_left = x.numel() < y.numel();
      const auto &data = table_left ? y : x;
      const auto &table = table_left ? x : y;
      if (data.shape() == out.shape() && data.stride(3) == 1 &&
          data.stride(1) == d && data.stride(2) == h * d &&
          table.ndim() == 4 && table.IsContiguous() && table.size(1) == 1 &&
          table.size(2) == s && table.size(3) == d)
        return {Pattern::Transposed, table_left, s * d, d, h};
      return {};
    }
    const auto &t = left ? x : y;
    if (full(t)) return {Pattern::Dense};
    const auto pad = out.ndim() - t.ndim();
    // Skip singleton axes. Accept expanded views as well as implicit broadcast.
    unsigned span = 1, extent = 1, width = 0;
    bool inner_broadcast = false;
    for (auto axis = out.ndim(); axis-- > 0;) {
      if (out.size(axis) == 1) continue;
      const auto stride = axis < pad || t.size(axis - pad) == 1 ? 0 : t.stride(axis - pad);
      if (stride && stride != span) return {};
      const bool broadcast = stride == 0;
      if (extent == 1) inner_broadcast = broadcast;
      if (inner_broadcast == broadcast) {
        if (width) return {}; // A second transition needs the general kernel.
      } else if (!width) {
        width = extent;
      }
      extent *= out.size(axis);
      if (stride) span *= out.size(axis);
    }
    if (!width) return {inner_broadcast ? Pattern::Scalar : Pattern::Dense, left};
    return {inner_broadcast ? Pattern::Rows : Pattern::Repeat, left, width};
  }
};

template <class T, unsigned N>
struct alignas(sizeof(T) * N) Pack {
  T values[N];
};

template <class T, unsigned N>
__device__ Pack<T, N> load_pack(const T *src) {
  Pack<T, N> p;
  __builtin_memcpy(&p, __builtin_assume_aligned(src, alignof(Pack<T, N>)), sizeof(p));
  return p;
}

// Each aligned pack belongs to a single row. Singleton and expanded axes
// contribute zero to the address, even when their stored strides differ.
struct MatrixLayout {
  using Stride = Tensor::Stride;
  static constexpr unsigned narrow = 2560, wide = 4096;
  Stride x = 0, y = 0, z = 0;
  unsigned rows = 0, columns = 0;
  bool left = false, coefficient = false;

  static MatrixLayout prepare(const Tensor &input, const Tensor &other, const Tensor &out) {
    if (out.ndim() != 3 || out.size(0) != 1 || out.size(1) < 256 || out.size(1) > 512 ||
        (out.size(2) != narrow && out.size(2) != wide) || out.stride(2) != 1)
      return {};
    const auto stride = [](const Tensor &t, unsigned back) -> Stride {
      if (t.ndim() < back || t.size(t.ndim() - back) == 1) return 0;
      return t.stride(t.ndim() - back);
    };
    const bool left = stride(input, 1) == 0;
    const auto &a = left ? other : input;
    const auto &b = left ? input : other;
    if (stride(a, 1) != 1 || stride(b, 1) > 1) return {};
    const bool coefficient = stride(b, 1) == 0;
    const auto lanes = 16 / out.element_size();
    if (stride(a, 2) % lanes || (!coefficient && stride(b, 2) % lanes) ||
        out.stride(1) % lanes)
      return {};
    return {stride(a, 2), stride(b, 2), out.stride(1), unsigned(out.size(1)),
            unsigned(out.size(2)), left, coefficient};
  }

  bool aligned(const Tensor &input, const Tensor &other, const Tensor &out) const {
    const auto packed = [](const Tensor &t) { return !(reinterpret_cast<std::uintptr_t>(t.data()) % 16); };
    return rows && packed(out) && packed(left ? other : input) &&
           (coefficient || packed(left ? input : other));
  }
};

template <class T, bool Coefficient>
__global__ void matrix_mul(const T *x, const T *y, T *out, MatrixLayout m) {
  constexpr unsigned lanes = 16 / sizeof(T);
  const unsigned offset = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
  if (offset >= m.rows * m.columns) return;
  const unsigned row = m.columns == MatrixLayout::wide ? offset / MatrixLayout::wide
                                                       : offset / MatrixLayout::narrow;
  const unsigned col = offset - row * m.columns;
  auto a = load_pack<T, lanes>(x + row * m.x + col);
  Pack<T, lanes> b;
  if constexpr (Coefficient) {
    const auto value = y[row * m.y];
#pragma unroll
    for (unsigned i = 0; i < lanes; ++i) b.values[i] = value;
  } else {
    b = load_pack<T, lanes>(y + row * m.y + col);
  }
  const MulOp<Device::Type::kHygon> mul;
#pragma unroll
  for (unsigned i = 0; i < lanes; ++i) {
    const auto u = m.left ? b.values[i] : a.values[i];
    const auto v = m.left ? a.values[i] : b.values[i];
    a.values[i] = mul(u, v);
    if constexpr (std::is_same_v<T, float>) {
      // The scalar fallback propagates the first NaN payload. Keep it even
      // if vectorization reverses the inputs of a commutative multiply.
      if (__builtin_isnan(u))
        a.values[i] = __uint_as_float(__float_as_uint(u) | 0x00400000u);
    }
  }
  __builtin_memcpy(__builtin_assume_aligned(out + row * m.z + col, 16), &a, sizeof(a));
}

template <class T>
void submit_matrix(cudaStream_t stream, MatrixLayout m, const Tensor &input,
                   const Tensor &other, const Tensor &out) {
  const T *x = static_cast<const T *>(m.left ? other.data() : input.data());
  const T *y = static_cast<const T *>(m.left ? input.data() : other.data());
  auto *z = static_cast<T *>(const_cast<void *>(out.data()));
  // Two full FP32 reads favor smaller blocks than a reused coefficient
  // or channel vector on gfx936.
  const bool two_rows = !m.coefficient && m.x && m.y;
  const unsigned threads = std::is_same_v<T, float> && two_rows ? 128 : 256;
  const unsigned tile = threads * (16 / sizeof(T));
  const unsigned blocks = (m.columns * m.rows + tile - 1) / tile;
  if (m.coefficient)
    matrix_mul<T, true><<<blocks, threads, 0, stream>>>(x, y, z, m);
  else
    matrix_mul<T, false><<<blocks, threads, 0, stream>>>(x, y, z, m);
}
} // namespace
