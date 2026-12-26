#pragma once

#include "linear.cuh"

namespace {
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
