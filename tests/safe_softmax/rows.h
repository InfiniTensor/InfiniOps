#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "SafeSoftmax fixtures require IEEE classifications and signed zeros"
#endif

namespace safe_rows {
// Repeat eight independent slices. A last-column exception prevents a
// prefix-only mask test from passing on a long row.
inline void fill(float *x, std::size_t rows, std::size_t width) {
  const auto inf = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  for (std::size_t r = 0; r < rows; ++r, x += width) {
    std::fill_n(x, width, -inf);
    switch (r % 8) {
    case 0: break;
    case 1: x[width / 2] = inf; break;
    case 2: x[width - 1] = nan; break;
    case 3: x[0] = 1.f; x[width - 1] = inf; break;
    case 4: x[0] = nan; x[1] = 1.f; break;
    case 5: x[width - 1] = -0.f; break;
    case 6: x[0] = x[width - 1] = -3.f; break;
    case 7: std::fill_n(x, width, 2.f); break;
    }
  }
}

inline bool matches(float value, std::size_t row, std::size_t col, std::size_t width) {
  switch (row % 8) {
  case 0: return value == 0.f && !std::signbit(value);
  case 1: case 2: case 3: case 4: return std::isnan(value);
  case 5: return value == (col == width - 1 ? 1.f : 0.f);
  case 6: return value == (col == 0 || col == width - 1 ? .5f : 0.f);
  default: return std::isfinite(value) && std::abs(value - 1.f / width) <= 1.e-6f;
  }
}
} // namespace safe_rows
