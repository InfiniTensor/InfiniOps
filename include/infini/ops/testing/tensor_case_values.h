#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infini::ops::testing {
namespace tensor_case_detail {
// Bounded static data encoding, not an expression or reference interpreter.
// The limit belongs to test fixtures, never to an operator's support domain.
template <class Float>
std::vector<Float> filled_values(std::size_t count, Float fill,
    std::initializer_list<std::pair<std::size_t, Float>> updates = {}) {
  if (count > 1000000 || !std::isfinite(fill))
    throw std::invalid_argument("invalid compact tensor-case data");
  std::vector<Float> result(count, fill);
  bool first = true;
  std::size_t previous = 0;
  for (const auto &entry : updates) {
    if (entry.first >= count || (!first && entry.first <= previous) || !std::isfinite(entry.second))
      throw std::invalid_argument("compact tensor-case updates must be finite, ordered, unique and in range");
    result[entry.first] = entry.second;
    first = false;
    previous = entry.first;
  }
  return result;
}
} // namespace tensor_case_detail

inline std::vector<float> filled_values(std::size_t count, float fill,
    std::initializer_list<std::pair<std::size_t, float>> updates = {}) {
  return tensor_case_detail::filled_values(count, fill, updates);
}

inline std::vector<double> filled_double_values(std::size_t count, double fill,
    std::initializer_list<std::pair<std::size_t, double>> updates = {}) {
  return tensor_case_detail::filled_values(count, fill, updates);
}

// Packed weights and exact indices must never round through float storage.
template <typename Integer = std::int64_t>
inline std::vector<Integer> integer_values(std::size_t count, typename std::vector<Integer>::value_type fill,
    std::initializer_list<std::pair<std::size_t, typename std::vector<Integer>::value_type>> updates = {}) {
  if (count > 1000000)
    throw std::invalid_argument("invalid compact integer tensor-case data");
  std::vector<Integer> result(count, fill);
  bool first = true;
  std::size_t previous = 0;
  for (const auto &entry : updates) {
    if (entry.first >= count || (!first && entry.first <= previous))
      throw std::invalid_argument("integer updates must be ordered, unique and in range");
    result[entry.first] = entry.second;
    first = false;
    previous = entry.first;
  }
  return result;
}
} // namespace infini::ops::testing
