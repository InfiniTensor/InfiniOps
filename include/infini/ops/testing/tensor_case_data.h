#pragma once

#include <infini/ops/detail/dtype.h>
#include <infini/ops/runtime.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <type_traits>
#include <variant>

namespace infini::ops::testing {
struct TensorCase {
  std::vector<float> initial, expected;
  Tensor::Shape shape;
  Tensor::Strides strides;
  bool present = true;
  DataType dtype = DataType::kFloat32;
  float absolute_tolerance = 1e-6f;
  std::vector<std::int64_t> integer_initial, integer_expected;
  bool host = false;
  std::vector<double> double_initial, double_expected;
  std::vector<std::uint64_t> unsigned_initial, unsigned_expected;
  // Optional per-element error term. Existing fixtures remain absolute-only.
  float relative_tolerance = 0;
};
using TensorCases = std::vector<TensorCase>;

template <class Half, class BFloat>
using BasicTensorCaseStorage = std::variant<std::vector<float>, std::vector<double>, std::vector<std::int8_t>,
    std::vector<std::int16_t>, std::vector<std::int32_t>, std::vector<std::int64_t>,
    std::vector<std::uint8_t>, std::vector<std::uint16_t>, std::vector<std::uint32_t>, std::vector<std::uint64_t>,
    std::vector<Half>, std::vector<BFloat>>;

template <class Int>
std::vector<Int> tensor_case_indices(const TensorCase &entry) {
  const auto &initial = [&]() -> const auto & {
    if constexpr (std::is_signed_v<Int>) return entry.integer_initial;
    else return entry.unsigned_initial;
  }();
  const auto &expected = [&]() -> const auto & {
    if constexpr (std::is_signed_v<Int>) return entry.integer_expected;
    else return entry.unsigned_expected;
  }();
  if (!initial.empty() || !expected.empty()) {
    if (!entry.initial.empty() || !entry.expected.empty() || initial.size() != expected.size())
      throw std::runtime_error("mixed or inconsistent integer tensor-case storage");
    for (const auto *values : {&initial, &expected})
      for (auto value : *values)
        if (value < std::numeric_limits<Int>::min() || value > std::numeric_limits<Int>::max())
          throw std::runtime_error("integer tensor-case data is outside its dtype");
    return {initial.begin(), initial.end()};
  }
  const auto limit = std::ldexp(1.0, std::numeric_limits<Int>::digits);
  for (const auto *values : {&entry.initial, &entry.expected})
    for (float value : *values)
      if (!std::isfinite(value) || value != std::trunc(value) || value < (std::is_signed_v<Int> ? -limit : 0) || value >= limit)
        throw std::runtime_error("tensor-case integer data is outside its dtype");
  return {entry.initial.begin(), entry.initial.end()};
}

template <class Convert>
auto reduced_tensor_case_values(const TensorCase &entry, Convert convert) {
  std::vector<decltype(convert(0.0f))> result;
  result.reserve(entry.initial.size());
  for (auto value : entry.initial)
    result.push_back(convert(value));
  return result;
}

template <class ToHalf, class ToBFloat>
auto make_tensor_case_storage(const TensorCase &entry, ToHalf to_half, ToBFloat to_bfloat)
    -> BasicTensorCaseStorage<decltype(to_half(0.0f)), decltype(to_bfloat(0.0f))> {
  if ((!entry.integer_initial.empty() || !entry.integer_expected.empty()) &&
      entry.dtype != DataType::kInt8 && entry.dtype != DataType::kInt16 &&
      entry.dtype != DataType::kInt32 && entry.dtype != DataType::kInt64)
    throw std::runtime_error("integer fixture storage requires an integer dtype");
  if ((!entry.unsigned_initial.empty() || !entry.unsigned_expected.empty()) &&
      entry.dtype != DataType::kUInt8 && entry.dtype != DataType::kUInt16 &&
      entry.dtype != DataType::kUInt32 && entry.dtype != DataType::kUInt64)
    throw std::runtime_error("unsigned fixture storage requires an unsigned dtype");
  if (entry.dtype != DataType::kFloat64 &&
      (!entry.double_initial.empty() || !entry.double_expected.empty()))
    throw std::runtime_error("double fixture storage requires a float64 dtype");
  if (infini::ops::detail::is_boolean_dtype(entry.dtype)) {
    static_assert(sizeof(bool) == sizeof(std::uint8_t), "boolean fixture requires byte storage");
    for (const auto *values : {&entry.initial, &entry.expected})
      for (auto value : *values)
        if (value != 0 && value != 1)
          throw std::runtime_error("boolean tensor-case data must be zero or one");
    return std::vector<std::uint8_t>(entry.initial.begin(), entry.initial.end());
  }
  switch (entry.dtype) {
  case DataType::kFloat16: return reduced_tensor_case_values(entry, to_half);
  case DataType::kBFloat16: return reduced_tensor_case_values(entry, to_bfloat);
  case DataType::kFloat32: return entry.initial;
  case DataType::kFloat64:
    if (!entry.initial.empty() || !entry.expected.empty() ||
        entry.double_initial.size() != entry.double_expected.size())
      throw std::runtime_error("mixed or inconsistent double tensor-case storage");
    return entry.double_initial;
  case DataType::kUInt8: return tensor_case_indices<std::uint8_t>(entry);
  case DataType::kUInt16: return tensor_case_indices<std::uint16_t>(entry);
  case DataType::kUInt32: return tensor_case_indices<std::uint32_t>(entry);
  case DataType::kUInt64: return tensor_case_indices<std::uint64_t>(entry);
  case DataType::kInt16: return tensor_case_indices<std::int16_t>(entry);
  case DataType::kInt8: return tensor_case_indices<std::int8_t>(entry);
  case DataType::kInt32: return tensor_case_indices<std::int32_t>(entry);
  case DataType::kInt64: return tensor_case_indices<std::int64_t>(entry);
  default: throw std::runtime_error("unsupported tensor-case storage dtype");
  }
}

template <class Element, class ToFloat>
void check_tensor_case(const TensorCase &entry, const std::vector<Element> &actual, ToFloat to_float) {
  const bool integer_storage = !entry.integer_initial.empty() || !entry.integer_expected.empty();
  const bool unsigned_storage = !entry.unsigned_initial.empty() || !entry.unsigned_expected.empty();
  const auto expected_size = unsigned_storage ? entry.unsigned_expected.size() : std::is_same_v<Element, double> ? entry.double_expected.size() :
      integer_storage ? entry.integer_expected.size() : entry.expected.size();
  if (actual.size() != expected_size ||
      !std::isfinite(entry.absolute_tolerance) || entry.absolute_tolerance < 0 ||
      !std::isfinite(entry.relative_tolerance) || entry.relative_tolerance < 0 ||
      (std::is_integral_v<Element> && entry.relative_tolerance != 0))
    throw std::runtime_error("invalid tensor-case golden or tolerance");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    bool matches;
    if constexpr (std::is_same_v<Element, double>) {
      matches = std::isfinite(actual[i]) &&
                std::abs(actual[i] - entry.double_expected[i]) <=
                    entry.absolute_tolerance + entry.relative_tolerance * std::abs(entry.double_expected[i]);
    } else if constexpr (std::is_integral_v<Element>) {
      matches = unsigned_storage ? static_cast<std::uint64_t>(actual[i]) == entry.unsigned_expected[i]
                                : integer_storage ? static_cast<std::int64_t>(actual[i]) == entry.integer_expected[i]
                                : static_cast<long double>(actual[i]) == entry.expected[i];
    } else {
      const float value = to_float(actual[i]);
      // Read-only FP32 classification fixtures can carry explicit IEEE inputs.
      const float expected = entry.expected[i];
      if (std::isnan(expected))
        matches = std::isnan(value);
      else if (std::isinf(expected))
        matches = value == expected;
      else
        matches = std::isfinite(value) && std::abs(value - expected) <=
                  entry.absolute_tolerance + entry.relative_tolerance * std::abs(expected);
    }
    if (!matches) {
      std::ostringstream reason;
      reason.precision(17);
      reason << "independent tensor-case golden mismatch at element " << i;
      if constexpr (std::is_same_v<Element, double>)
        reason << " actual=" << actual[i] << " expected=" << entry.double_expected[i];
      else if constexpr (!std::is_integral_v<Element>)
        reason << " actual=" << to_float(actual[i]) << " expected=" << entry.expected[i];
      throw std::runtime_error(reason.str());
    }
  }
}
} // namespace infini::ops::testing
