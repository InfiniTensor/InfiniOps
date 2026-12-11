#pragma once

#include <infini/ops/runtime.h>
#include <infini/rt/cpu/data_type_.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace infini::ops::cpu {

inline bool row_l2_matrix_bytes(const Tensor &tensor, std::size_t &bytes) {
  if (tensor.strides().size() != 2)
    return false;
  const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                     tensor.element_size();
  const auto rows = tensor.size(0), cols = tensor.size(1);
  if (rows > limit || cols > limit || tensor.stride(0) < 0 || tensor.stride(1) < 0)
    return false;
  if (!rows || !cols) {
    bytes = 0;
    return true;
  }
  if ((cols > 1 && tensor.stride(1) != 1) ||
      (rows > 1 && tensor.stride(0) != static_cast<std::ptrdiff_t>(cols)) ||
      rows > limit / cols)
    return false;
  bytes = rows * cols * tensor.element_size();
  return true;
}

inline bool row_l2_valid_address(const Tensor &tensor, std::size_t bytes) {
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
  return !bytes ||
         (address && address % tensor.element_size() == 0 &&
          address <= std::numeric_limits<std::uintptr_t>::max() - bytes);
}

// Both views have the same rank, extents and element size. Metadata has already
// been validated, including dense layout when qualifying a new invocation.
inline bool row_l2_storage_supported(const Tensor &input, const Tensor &out,
                                     std::size_t bytes) {
  if (!row_l2_valid_address(input, bytes) || !row_l2_valid_address(out, bytes))
    return false;
  const auto src = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  const bool overlap = bytes && src < dst + bytes && dst < src + bytes;
  return !overlap || (src == dst && input.strides() == out.strides());
}

inline bool row_l2_dense_storage_supported(const Tensor &input, const Tensor &out) {
  std::size_t input_bytes = 0, out_bytes = 0;
  return row_l2_matrix_bytes(input, input_bytes) && row_l2_matrix_bytes(out, out_bytes) &&
         input_bytes == out_bytes &&
         row_l2_storage_supported(input, out, input_bytes);
}

template <class T> float row_l2_load(T value) {
  if constexpr (std::is_same_v<T, float>)
    return value;
  else
    return value.ToFloat();
}

template <class T> T row_l2_round(float value) {
  if constexpr (std::is_same_v<T, float>) {
    return value;
  } else {
    if constexpr (std::is_same_v<T, infini::rt::BFloat16>) {
      if (std::isnan(value))
        return T{std::uint16_t{0x7FC0}};
    }
    return T::FromFloat(value);
  }
}

template <class T> float row_l2_sum_squares(const T *input, std::size_t count) {
  if (count > 32) {
    const auto half = count / 2;
    const float left = row_l2_sum_squares(input, half);
    const float right = row_l2_sum_squares(input + half, count - half);
    return left + right;
  }
  float partial[32] = {};
  for (std::size_t i = 0; i < count; ++i) {
    const float value = row_l2_load(input[i]);
    partial[i] = value * value;
  }
  for (std::size_t step = 1; step < 32; step *= 2)
    for (std::size_t i = 0; i < 32; i += 2 * step)
      partial[i] = partial[i] + partial[i + step];
  return partial[0];
}

template <class T>
void submit_row_l2_normalize(const void *input, void *out, std::size_t rows,
                             std::size_t cols, double eps) {
  if (!rows || !cols)
    return;
  const auto *src = static_cast<const T *>(input);
  auto *dst = static_cast<T *>(out);
  const float epsilon = eps > std::numeric_limits<float>::max()
                            ? std::numeric_limits<float>::infinity()
                            : static_cast<float>(eps);
  const float eps_t = row_l2_load(row_l2_round<T>(epsilon));
#pragma omp parallel for
  for (std::size_t row = 0; row < rows; ++row) {
    const auto offset = row * cols;
    const float norm = row_l2_load(
        row_l2_round<T>(std::sqrt(row_l2_sum_squares(src + offset, cols))));
    const float denominator = std::isnan(norm) ? norm : (norm < eps_t ? eps_t : norm);
    for (std::size_t col = 0; col < cols; ++col) {
      const float value = row_l2_load(src[offset + col]);
      dst[offset + col] = row_l2_round<T>(value / denominator);
    }
  }
}

} // namespace infini::ops::cpu
