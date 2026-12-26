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

template <Pattern P, class T, unsigned N>
__global__ void linear_mul(const T *x, const T *y, T *out, unsigned count,
                           unsigned width, bool left, unsigned channels, unsigned heads) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const MulOp<Device::Type::kHygon> mul;
  if (i >= count / N) {
    // One lane handles the tail. Repeat and Transposed always use whole packs.
    if constexpr (N > 1 && (P == Pattern::Scalar || P == Pattern::Dense || P == Pattern::SplitRows)) {
      if (i == count / N) {
        for (unsigned j = i * N; j < count; ++j) {
          const auto a = x[j];
          const auto b = y[P == Pattern::Scalar ? 0 : P == Pattern::SplitRows ? j / width : j];
          out[j] = left ? mul(b, a) : mul(a, b);
        }
      }
    }
    return;
  }
  unsigned index = i;
  if constexpr (P == Pattern::Transposed) {
    const auto head = i / width;
    const auto offset = i - head * width;
    const auto token = offset / channels;
    index = (token * heads + head) * channels + (offset - token * channels);
  }
  auto a = load_pack<T, N>(x + index * N);
  Pack<T, N> b;
  if constexpr (P == Pattern::Dense || P == Pattern::Repeat || P == Pattern::Transposed) {
    b = load_pack<T, N>(y + (P == Pattern::Dense ? i : i % width) * N);
  } else if constexpr (P == Pattern::SplitRows) {
    // Width in elements. With width >= N a pack touches at most two rows.
    const auto row = i * N / width;
    const auto remaining = width - (i * N - row * width);
    const auto first = y[row];
    const auto last = remaining < N ? y[row + 1] : first;
#pragma unroll
    for (unsigned j = 0; j < N; ++j) b.values[j] = j < remaining ? first : last;
  } else {
#pragma unroll
    for (unsigned j = 0; j < N; ++j) b.values[j] = y[P == Pattern::Scalar ? 0 : i / width];
  }
#pragma unroll
  for (unsigned j = 0; j < N; ++j) {
    const auto u = a.values[j], v = b.values[j];
    a.values[j] = left ? mul(v, u) : mul(u, v);
  }
  __builtin_memcpy(__builtin_assume_aligned(out + i * N, alignof(Pack<T, N>)), &a, sizeof(a));
}

template <class T, unsigned N>
void launch_linear(cudaStream_t stream, LinearLayout layout, const T *x, const T *y,
                   T *out, unsigned count) {
  const unsigned blocks = (count - 1) / (256 * N) + 1;
  const auto launch = [&](auto tag) {
    linear_mul<decltype(tag)::value, T, N><<<blocks, 256, 0, stream>>>(
        x, y, out, count, layout.pattern == Pattern::SplitRows ? layout.width : layout.width / N,
        layout.left, layout.channels / N, layout.heads);
  };
  switch (layout.pattern) {
  case Pattern::Dense: return launch(std::integral_constant<Pattern, Pattern::Dense>{});
  case Pattern::Scalar: return launch(std::integral_constant<Pattern, Pattern::Scalar>{});
  case Pattern::Repeat: return launch(std::integral_constant<Pattern, Pattern::Repeat>{});
  case Pattern::Rows: return launch(std::integral_constant<Pattern, Pattern::Rows>{});
  case Pattern::SplitRows: return launch(std::integral_constant<Pattern, Pattern::SplitRows>{});
  case Pattern::Transposed: return launch(std::integral_constant<Pattern, Pattern::Transposed>{});
  default: throw std::logic_error("Unexpected Hygon Mul layout");
  }
}

template <class T>
void submit_linear(cudaStream_t stream, LinearLayout layout, const Tensor &input,
                   const Tensor &other, const Tensor &out) {
  const T *x = static_cast<const T *>(layout.left ? other.data() : input.data());
  const T *y = static_cast<const T *>(layout.left ? input.data() : other.data());
  auto *z = static_cast<T *>(const_cast<void *>(out.data()));
  const unsigned count = out.numel();
  constexpr unsigned lanes = 16 / sizeof(T);
  // Recheck addresses on rebind. Vector reads of the repeated operand
  // must not cross a wrap or a transposed channel boundary.
  auto addresses = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(z);
  if (layout.pattern == Pattern::Dense || layout.pattern == Pattern::Repeat ||
      layout.pattern == Pattern::Transposed)
    addresses |= reinterpret_cast<std::uintptr_t>(y);
  const bool packable = layout.pattern == Pattern::Rows
                            ? layout.width >= lanes
                            : layout.width % lanes == 0 && layout.channels % lanes == 0;
  if (!(addresses % 16) && packable) {
    if (layout.pattern == Pattern::Rows && layout.width % lanes)
      layout.pattern = Pattern::SplitRows;
    launch_linear<T, lanes>(stream, layout, x, y, z, count);
  } else {
    launch_linear<T, 1>(stream, layout, x, y, z, count);
  }
}
} // namespace
