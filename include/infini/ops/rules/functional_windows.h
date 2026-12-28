#pragma once

#include <infini/ops/rules/functional_geometry.h>
#include <infini/ops/rules/functional_shapes.h>

namespace infini::ops::rules::functional_metadata {

// Normalize an optional singleton spatial parameter. An explicit empty
// stride means kernel size for pooling only.
inline bool spatial_arg(const Axes &v, std::size_t rank) {
  return v.size() == 1 || v.size() == rank;
}
inline std::int64_t component(const Axes &v, std::size_t i) {
  return v[v.size() == 1 ? 0 : i];
}

// Evaluate one axis in checked storage-sized arithmetic. In ceil mode the
// last window may overlap the right edge but cannot start in right padding.
inline bool window_length(std::size_t input, std::size_t kernel, std::int64_t step,
                          std::int64_t pad, std::int64_t dilation, std::size_t &out,
                          bool ceil = false, bool transposed = false, std::int64_t extra = 0) {
  if (!input || !kernel || step <= 0 || pad < 0 || dilation <= 0 || extra < 0) return false;
  auto width = kernel - 1;
  if (!multiply(width, dilation) || !add(width, 1)) return false;
  const auto padding = static_cast<std::size_t>(pad);
  if (transposed) {
    if (extra >= step && extra >= dilation) return false;
    out = input - 1;
    if (!multiply(out, step) || !add(out, width) || !add(out, extra) || out <= padding * 2) return false;
    out -= padding * 2;
    return true;
  }
  if (!add(input, padding)) return false;
  const auto last = input;
  if (!add(input, padding) || !add(input, ceil ? step - 1 : 0) || input < width) return false;
  out = (input - width) / step + 1;
  if (ceil && (out - 1) * step >= last) --out;
  return out > 0;
}

inline bool pool(const Tensor &x, const Tensor &y, std::size_t rank, const Axes &kernel,
                 const Axes &stride, const Axes &pad, const Axes &dilation, bool ceil) {
  if ((x.ndim() != rank + 1 && x.ndim() != rank + 2) || y.ndim() != x.ndim() ||
      !spatial_arg(kernel, rank) || (!stride.empty() && !spatial_arg(stride, rank)) ||
      !spatial_arg(pad, rank) || !spatial_arg(dilation, rank)) return false;
  const auto start = x.ndim() - rank;
  for (std::size_t i = 0; i < start; ++i)
    if (x.size(i) != y.size(i)) return false;
  for (std::size_t i = 0; i < rank; ++i) {
    const auto k = component(kernel, i), p = component(pad, i);
    std::size_t n;
    if (k <= 0 || p > k / 2 ||
        !window_length(x.size(start + i), k, stride.empty() ? k : component(stride, i),
                       p, component(dilation, i), n, ceil) || n != y.size(start + i)) return false;
  }
  return true;
}

inline bool convolution(const Tensor &x, const Tensor &w, const Maybe &bias, const Tensor &y,
                        const Axes &stride, const Axes &pad, const Axes &dilation,
                        std::int64_t groups, bool transpose, const Axes &extra, std::size_t rank) {
  if (w.ndim() < 3 || w.ndim() > 5 || (rank && rank + 2 != w.ndim()) || groups <= 0) return false;
  rank = w.ndim() - 2;
  if ((x.ndim() != rank + 1 && x.ndim() != rank + 2) || x.ndim() != y.ndim() ||
      !spatial_arg(stride, rank) || !spatial_arg(pad, rank) || !spatial_arg(dilation, rank) ||
      !spatial_arg(extra, rank) || x.dtype() != w.dtype() || w.size(0) % groups) return false;
  const auto channel = x.ndim() - rank - 1;
  std::size_t grouped = w.size(1);
  if (!multiply(grouped, groups)) return false;
  const auto channels = transpose ? grouped : w.size(0);
  if ((channel && x.size(0) != y.size(0)) || x.size(channel) != (transpose ? w.size(0) : grouped) ||
      y.size(channel) != channels || (bias && (bias->dtype() != x.dtype() || !exactly(*bias, {channels}))))
    return false;
  for (std::size_t i = 0; i < rank; ++i) {
    std::size_t n;
    if (!window_length(x.size(channel + 1 + i), w.size(2 + i), component(stride, i),
                       component(pad, i), component(dilation, i), n, false, transpose,
                       component(extra, i)) || y.size(channel + 1 + i) != n) return false;
  }
  return true;
}

inline bool convolution(const Tensor &x, const Tensor &w, const Maybe &bias, const Tensor &y,
                        const Axes &stride, const std::string &mode, const Axes &dilation,
                        std::int64_t groups, bool transpose, const Axes &extra, std::size_t rank) {
  if (mode == "valid") return convolution(x, w, bias, y, stride, Axes{0}, dilation, groups, transpose, extra, rank);
  if (mode != "same" || transpose || w.ndim() < 3 || w.ndim() > 5 ||
      (rank && rank + 2 != w.ndim()) || groups <= 0) return false;
  rank = w.ndim() - 2;
  if ((x.ndim() != rank + 1 && x.ndim() != rank + 2) || !spatial_arg(stride, rank) ||
      !spatial_arg(dilation, rank) || !std::all_of(stride.begin(), stride.end(), [](auto s){return s == 1;}) ||
      !std::all_of(dilation.begin(), dilation.end(), [](auto d){return d > 0;})) return false;
  auto shape = sizes(x);
  auto &channels = shape[x.ndim() - rank - 1];
  auto grouped = static_cast<std::size_t>(w.size(1));
  if (!multiply(grouped, groups) || grouped != channels || w.size(0) % groups) return false;
  channels = w.size(0);
  return x.dtype() == w.dtype() && matches(y, shape) &&
         (!bias || (bias->dtype() == x.dtype() && exactly(*bias, {channels})));
}

inline bool time_convolution(const Tensor &x, const Tensor &w, const Tensor &bias, const Tensor &y,
                             std::int64_t pad) {
  std::size_t n;
  return x.ndim() == 3 && w.ndim() == 3 && x.size(2) == w.size(1) &&
         x.dtype() == w.dtype() && x.dtype() == bias.dtype() && exactly(bias, {w.size(2)}) &&
         window_length(x.size(0), w.size(0), 1, pad, 1, n) && exactly(y, {n, x.size(1), w.size(2)});
}

inline bool unpool(const Tensor &x, const Tensor &indices, const Tensor &out, const Axes &size,
                   std::size_t rank) {
  return (x.ndim() == rank + 1 || x.ndim() == rank + 2) && x.shape() == indices.shape() &&
         indices.dtype() == DataType::kInt64 && size.size() == rank && spatial(x, out, size);
}

inline bool columns(const Tensor &x, const Tensor &y, const Axes &kernel, const Axes &stride,
                    const Axes &pad, const Axes &dilation, const Axes &image_size) {
  const bool fold = !image_size.empty();
  const Tensor &image = fold ? y : x, &matrix = fold ? x : y;
  if ((image.ndim() != 3 && image.ndim() != 4) || image.ndim() != matrix.ndim() + 1 ||
      kernel.size() != 2 || stride.size() != 2 || pad.size() != 2 || dilation.size() != 2 ||
      (fold && (image_size.size() != 2 || !spatial(image, image, image_size)))) return false;
  const auto channel = image.ndim() - 3;
  if (channel && matrix.size(0) != image.size(0)) return false;
  std::size_t rows = image.size(channel), cols = 1;
  for (std::size_t i = 0; i < 2; ++i) {
    std::size_t n;
    if (kernel[i] <= 0 || !multiply(rows, kernel[i]) ||
        !window_length(image.size(channel + 1 + i), kernel[i], stride[i], pad[i], dilation[i], n) ||
        !multiply(cols, n)) return false;
  }
  return matrix.size(channel) == rows && matrix.size(channel + 1) == cols;
}

inline bool affine_grid(const Tensor &theta, const Tensor &grid, const Axes &size) {
  if (size.size() != 4 && size.size() != 5) return false;
  const auto rank = size.size() - 2;
  if (!std::all_of(size.begin(), size.end(), [](auto i){return i > 0;}) ||
      !exactly(theta, {static_cast<std::size_t>(size[0]), rank, rank + 1}) ||
      grid.ndim() != size.size() || grid.size(0) != theta.size(0) || grid.size(rank + 1) != rank) return false;
  for (std::size_t i = 0; i < rank; ++i)
    if (!extent(size[i + 2], grid.size(i + 1))) return false;
  return true;
}

inline bool sampled_grid(const Tensor &x, const Tensor &grid, const Tensor &out,
                         std::int64_t interpolation, std::int64_t padding, std::size_t rank) {
  if ((x.ndim() != 4 && x.ndim() != 5) || (rank && x.ndim() != rank + 2) ||
      x.ndim() != grid.ndim() || x.ndim() != out.ndim() || grid.size(0) != x.size(0) ||
      grid.size(x.ndim() - 1) != x.ndim() - 2 || x.size(0) != out.size(0) || x.size(1) != out.size(1) ||
      x.dtype() != grid.dtype() || interpolation < 0 || interpolation > (x.ndim() == 4 ? 2 : 1) ||
      padding < 0 || padding > 2) return false;
  for (std::size_t i = 2; i < x.ndim(); ++i)
    if (out.size(i) != grid.size(i - 1)) return false;
  return true;
}

inline bool padded(const Tensor &x, const Tensor &out, const Axes &pad,
                   const std::string &mode, std::size_t rank) {
  if (pad.size() % 2 || pad.size() / 2 > x.ndim() || out.ndim() != x.ndim() ||
      (rank && pad.size() != 2 * rank)) return false;
  rank = pad.size() / 2;
  if (mode != "constant" && ((mode != "reflect" && mode != "replicate" && mode != "circular") ||
      !rank || rank > 3 || (x.ndim() != rank + 1 && x.ndim() != rank + 2))) return false;
  for (std::size_t i = 0; i < x.ndim(); ++i) {
    const auto d = x.ndim() - 1 - i;
    std::size_t n = x.size(d);
    if (i < rank) {
      for (auto side : {pad[2 * i], pad[2 * i + 1]}) {
        if (side >= 0) {
          const auto amount = static_cast<std::size_t>(side);
          if ((mode == "reflect" && amount >= x.size(d)) ||
              (mode == "circular" && amount > x.size(d)) || !add(n, amount)) return false;
        } else {
          const auto amount = static_cast<std::size_t>(-(side + 1)) + 1;
          if (amount > n) return false;
          n -= amount;
        }
      }
    }
    if (n != out.size(d)) return false;
  }
  return true;
}
} // namespace infini::ops::rules::functional_metadata
