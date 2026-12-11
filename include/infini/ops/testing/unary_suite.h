#pragma once
#include <infini/ops/testing/binary_suite.h>

#include <type_traits>

namespace infini::ops::testing {
struct UnaryCase {
  std::vector<float> input, initial, expected;
  Tensor::Shape input_shape, output_shape;
  Tensor::Strides input_strides, output_strides;
};

template <class Output>
void check_unary_storage(const UnaryCase &fixture, const std::vector<float> &input,
                         const std::vector<Output> &output) {
  if (input != fixture.input)
    throw std::runtime_error("provider mutated a read-only unary input");
  if (output.size() != fixture.expected.size())
    throw std::runtime_error("unary suite golden cardinality mismatch");
  for (std::size_t i = 0; i < output.size(); ++i) {
    bool matches;
    if constexpr (std::is_integral_v<Output>)
      matches = static_cast<long double>(output[i]) == fixture.expected[i];
    else
      matches = std::isfinite(output[i]) && std::abs(output[i] - fixture.expected[i]) <= 1e-6f;
    if (!matches)
      throw std::runtime_error("independent unary golden mismatch");
  }
}

template <class Output, DataType OutputType, class Invoke>
void run_unary_storage_case(const UnaryCase &fixture, Invoke invoke) {
  auto input = fixture.input;
  std::vector<Output> output(fixture.initial.begin(), fixture.initial.end());
  const Device device(Device::Type::kCpu);
  invoke(Tensor(input.data(), fixture.input_shape, DataType::kFloat32, device,
                suite_strides(fixture.input_shape, fixture.input_strides)),
         Tensor(output.data(), fixture.output_shape, OutputType, device,
                suite_strides(fixture.output_shape, fixture.output_strides)));
  check_unary_storage(fixture, input, output);
}

template <class Invoke>
void run_unary_case(const UnaryCase &fixture, Invoke invoke) {
  run_unary_storage_case<float, DataType::kFloat32>(fixture, invoke);
}

template <class Invoke>
void run_float_to_double_case(const UnaryCase &fixture, Invoke invoke) {
  run_unary_storage_case<double, DataType::kFloat64>(fixture, invoke);
}

template <class Attribute, class Invoke>
void run_unary_case(const UnaryCase &fixture, Attribute attr, Invoke invoke) {
  run_unary_case(fixture, [&](const Tensor &input, const Tensor &out) {
    invoke(input, attr, out);
  });
}
} // namespace infini::ops::testing
