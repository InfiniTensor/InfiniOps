#pragma once
// Public, independent test data/oracle/checking. No provider/private headers,
// CUDA, Torch, registry or kernel implementation is required by this component.
#include <infini/rt.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace infini::ops::testing {
using RmsTensor = infini::rt::TensorView;
struct RmsNormCase {
  std::vector<float> input, weight, initial, expected;
  RmsTensor::Shape input_shape, weight_shape, output_shape;
  RmsTensor::Strides input_strides, weight_strides, output_strides;
};
struct RmsNormLayout {
  RmsTensor::Shape shape;
  RmsTensor::Strides strides;
  std::size_t offset = 0;
};
inline constexpr unsigned rms_norm_suite_version = 1;
inline void rms_require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}
inline RmsTensor::Strides rms_contiguous(const RmsTensor::Shape &shape) {
  RmsTensor::Strides strides(shape.size(), 1);
  for (std::size_t i = shape.size(); i > 1; --i)
    strides[i - 2] = strides[i - 1] * shape[i - 1];
  return strides;
}
inline std::vector<std::size_t> rms_row_offsets(const RmsNormLayout &layout) {
  rms_require(layout.shape.size() == 2 || layout.shape.size() == 3,
              "RMS fixture requires rank 2 or 3");
  rms_require(layout.strides.size() == layout.shape.size() &&
                  layout.strides.back() == 1 && layout.shape.back() > 0,
              "RMS fixture requires a nonempty contiguous normalized axis");
  for (auto stride : layout.strides)
    rms_require(stride >= 0, "RMS fixture does not qualify negative strides");
  std::vector<std::size_t> result;
  const auto heads = layout.shape.size() == 3 ? layout.shape[1] : 1;
  for (std::size_t batch = 0; batch < layout.shape[0]; ++batch)
    for (std::size_t head = 0; head < heads; ++head)
      result.push_back(
          layout.offset + batch * layout.strides[0] +
          (layout.shape.size() == 3 ? head * layout.strides[1] : 0));
  return result;
}
inline std::size_t rms_storage_size(const RmsNormLayout &layout) {
  const auto rows = rms_row_offsets(layout);
  return (rows.empty() ? layout.offset
                       : *std::max_element(rows.begin(), rows.end()) +
                             layout.shape.back()) +
         3; // Always retain real guard storage, including empty batches.
}
template <class T>
inline constexpr bool rms_reduced = std::is_same_v<T, infini::rt::Float16> ||
                                    std::is_same_v<T, infini::rt::BFloat16>;
template <class T> T rms_number(long double value) {
  if constexpr (rms_reduced<T>)
    return T::FromFloat(static_cast<float>(value));
  else
    return static_cast<T>(value);
}
template <class T> long double rms_numeric(T value) {
  if constexpr (rms_reduced<T>)
    return value.ToFloat();
  else
    return value;
}
template <class T> struct RmsTolerance {
  // The original public test_rms_norm.py tolerances. CPU f64 also computes
  // in float in the fixed implementation, so it uses the f32 oracle bound.
  static constexpr double rtol = std::is_same_v<T, infini::rt::BFloat16> ? 2e-2
                                 : std::is_same_v<T, infini::rt::Float16>
                                     ? 1e-2
                                     : 1e-4;
  static constexpr double atol = rms_reduced<T> ? 1e-2 : 1e-4;
};
template <class T>
void rms_exact(const std::vector<T> &actual, const std::vector<T> &expected,
               const std::string &label) {
  rms_require(actual.size() == expected.size(), label + ": storage size");
  rms_require(std::memcmp(actual.data(), expected.data(),
                          actual.size() * sizeof(T)) == 0,
              label + ": immutable data/guard bytes changed");
}

// Scalar mathematical oracle: long-double sum and sqrt, not a copied kernel
// reduction or an output from another provider. Inputs are already quantized
// to the tested storage types; only the final output is rounded to T.
template <class T, class W>
std::vector<T>
rms_reference(const std::vector<T> &input, const std::vector<W> &weight,
              const std::vector<T> &initial, const RmsNormLayout &in_layout,
              const RmsNormLayout &out_layout, float eps) {
  rms_require(std::isfinite(eps) && eps >= 0,
              "RMS oracle epsilon must be finite and nonnegative");
  rms_require(in_layout.shape == out_layout.shape,
              "RMS fixture input/output shape differs");
  const auto in_rows = rms_row_offsets(in_layout);
  const auto out_rows = rms_row_offsets(out_layout);
  const auto width = in_layout.shape.back();
  rms_require(weight.size() >= width, "RMS fixture weight too small");
  auto expected = initial;
  std::vector<bool> written(initial.size(), false);
  for (std::size_t row = 0; row < in_rows.size(); ++row) {
    rms_require(in_rows[row] + width <= input.size() &&
                    out_rows[row] + width <= expected.size(),
                "RMS fixture strided span exceeds storage");
    long double sum = 0;
    for (std::size_t col = 0; col < width; ++col) {
      const auto x = rms_numeric(input[in_rows[row] + col]);
      rms_require(std::isfinite(x), "RMS oracle input is not finite");
      sum += x * x;
    }
    const long double denominator = std::sqrt(sum / width + eps);
    rms_require(denominator > 0 && std::isfinite(denominator),
                "RMS fixture denominator is invalid");
    for (std::size_t col = 0; col < width; ++col) {
      const auto index = out_rows[row] + col;
      rms_require(!written[index], "RMS fixture output rows overlap");
      written[index] = true;
      expected[index] = rms_number<T>(rms_numeric(input[in_rows[row] + col]) /
                                      denominator * rms_numeric(weight[col]));
    }
  }
  return expected;
}
template <class T>
void rms_check_output(const std::vector<T> &actual,
                      const std::vector<T> &expected,
                      const RmsNormLayout &layout, const std::string &label) {
  rms_require(actual.size() == expected.size(), label + ": cardinality");
  std::vector<bool> logical(actual.size(), false);
  for (auto row : rms_row_offsets(layout))
    for (std::size_t col = 0; col < layout.shape.back(); ++col) {
      rms_require(row + col < logical.size(), label + ": output span");
      logical[row + col] = true;
    }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!logical[i]) {
      rms_require(std::memcmp(&actual[i], &expected[i], sizeof(T)) == 0,
                  label + ": padding/guard changed at " + std::to_string(i));
      continue;
    }
    const auto a = rms_numeric(actual[i]), e = rms_numeric(expected[i]);
    rms_require(std::isfinite(a) && std::isfinite(e) &&
                    std::abs(a - e) <= RmsTolerance<T>::atol +
                                           RmsTolerance<T>::rtol * std::abs(e),
                label + ": independent reference mismatch at " +
                    std::to_string(i));
  }
}

// Frozen deterministic data shared by typed CPU/NVIDIA and canonical tests.
// The historical legacy matrix retains its original source; these factories
// produce precisely the same storage and layouts for direct byte comparison.
struct RmsNormFixture {
  std::string name;
  RmsNormLayout input, output;
  float eps = .25f;
  bool alias = false, zero = false;
};
inline std::vector<RmsNormFixture> rms_public_fixtures() {
  std::vector<RmsNormFixture> result;
  auto contiguous = [&](const char *name, RmsTensor::Shape shape,
                        float eps = .25f, bool zero = false) {
    RmsNormLayout layout{shape, rms_contiguous(shape), 2};
    result.push_back({name, layout, layout, eps, false, zero});
  };
  contiguous("two_dimensional", {2, 3});
  contiguous("epsilon_zero", {2, 5}, 0.f);
  contiguous("zero_input", {2, 3}, 1e-5f, true);
  contiguous("single_feature", {3, 1});
  contiguous("width64", {2, 64}, 1e-6f);
  contiguous("width128", {2, 128}, 1e-5f);
  contiguous("width2048", {2, 2048});
  contiguous("three_dimensional", {2, 3, 7});
  result.push_back(
      {"padded_rows", {{2, 2, 5}, {19, 7, 1}, 2}, {{2, 2, 5}, {23, 9, 1}, 3}});
  result.push_back({"transposed_rows",
                    {{2, 3, 5}, {7, 19, 1}, 2},
                    {{2, 3, 5}, {9, 23, 1}, 3}});
  result.push_back({"exact_input_alias",
                    {{2, 2, 7}, {20, 9, 1}, 2},
                    {{2, 2, 7}, {20, 9, 1}, 2},
                    .25f,
                    true});
  contiguous("empty_batch", {0, 7});
  return result;
}
template <class T>
std::vector<T> rms_fixture_input(const RmsNormFixture &fixture,
                                 int variant = 0) {
  std::vector<T> data(rms_storage_size(fixture.input), rms_number<T>(-37));
  std::size_t ordinal = 0;
  for (auto row : rms_row_offsets(fixture.input))
    for (std::size_t col = 0; col < fixture.input.shape.back(); ++col) {
      const int value = static_cast<int>((ordinal * 7 + variant) % 29) - 14;
      data[row + col] = rms_number<T>(fixture.zero ? 0 : value / 8.0L);
      ++ordinal;
    }
  return data;
}
template <class W> std::vector<W> rms_fixture_weight(std::size_t width) {
  std::vector<W> data(width + 3, rms_number<W>(-39));
  for (std::size_t i = 0; i < width; ++i)
    data[i] = rms_number<W>((static_cast<int>(i % 9) - 4) / 4.0L);
  return data;
}
template <class T>
std::vector<T> rms_fixture_initial(const RmsNormFixture &fixture) {
  std::vector<T> data(rms_storage_size(fixture.output), rms_number<T>(-43));
  for (auto row : rms_row_offsets(fixture.output))
    for (std::size_t col = 0; col < fixture.output.shape.back(); ++col)
      data[row + col] = rms_number<T>(std::nanf(""));
  return data;
}

// Registry/transport independent: generator supplies a callable for each
// selected provider and another for the functional entry. Every invocation
// receives fresh storage; unsupported cases must fail, never silently skip.
template <class Invoke>
void run_rms_norm_cpu_case(const RmsNormCase &fixture, float eps,
                           Invoke invoke) {
  auto input = fixture.input, weight = fixture.weight, output = fixture.initial;
  const auto is = fixture.input_strides.empty()
                      ? rms_contiguous(fixture.input_shape)
                      : fixture.input_strides;
  const auto ws = fixture.weight_strides.empty()
                      ? rms_contiguous(fixture.weight_shape)
                      : fixture.weight_strides;
  const auto os = fixture.output_strides.empty()
                      ? rms_contiguous(fixture.output_shape)
                      : fixture.output_strides;
  rms_require(fixture.weight_shape.size() == 1 && ws.size() == 1 && ws[0] == 1,
              "RMS public fixture requires contiguous vector weight");
  const RmsNormLayout il{fixture.input_shape, is}, ol{fixture.output_shape, os};
  const auto oracle = rms_reference(input, weight, output, il, ol, eps);
  // Separate literal goldens are mandatory and checked against the independent
  // oracle too, so a malformed golden cannot silently bless a bad provider.
  rms_check_output(fixture.expected, oracle, ol, "RMS public golden");
  std::vector<bool> logical(output.size(), false);
  for (auto row : rms_row_offsets(ol))
    for (std::size_t col = 0; col < ol.shape.back(); ++col)
      logical[row + col] = true;
  for (std::size_t i = 0; i < output.size(); ++i)
    if (logical[i])
      output[i] = std::nanf("");
  const infini::rt::Device device(infini::rt::Device::Type::kCpu);
  invoke(RmsTensor(input.data(), fixture.input_shape,
                   infini::rt::DataType::kFloat32, device, is),
         RmsTensor(weight.data(), fixture.weight_shape,
                   infini::rt::DataType::kFloat32, device, ws),
         eps,
         RmsTensor(output.data(), fixture.output_shape,
                   infini::rt::DataType::kFloat32, device, os));
  rms_exact(input, fixture.input, "RMS input");
  rms_exact(weight, fixture.weight, "RMS weight");
  rms_check_output(output, fixture.expected, ol, "RMS public output");
}
} // namespace infini::ops::testing
