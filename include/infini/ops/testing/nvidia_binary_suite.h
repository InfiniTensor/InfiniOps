#pragma once
#include <infini/ops/testing/nvidia_unary_suite.h>

namespace infini::ops::testing {
// Shared device storage and comparison for a value tensor plus int64 indices.
// Values and mathematical goldens are supplied by the public suite.
template <class Invoke>
void run_nvidia_indexed_case(const BinaryCase &fixture, Invoke invoke) {
  nvidia_suite::check(cudaSetDevice(0));
  const Device device(Device::Type::kNvidia, 0);
  std::vector<std::int64_t> indices;
  const auto limit = std::ldexp(1.0, 63);
  for (float value : fixture.other) {
    if (!std::isfinite(value) || value != std::trunc(value) ||
        value < -limit || value >= limit)
      throw std::runtime_error("suite index is outside int64");
    indices.push_back(static_cast<std::int64_t>(value));
  }
  auto input = nvidia_suite::buffer(fixture.input);
  auto index = nvidia_suite::buffer(indices);
  auto output = nvidia_suite::buffer(fixture.initial);
  invoke(Tensor(input.get(), fixture.input_shape, DataType::kFloat32, device,
                suite_strides(fixture.input_shape, fixture.input_strides)),
         Tensor(index.get(), fixture.other_shape, DataType::kInt64, device,
                suite_strides(fixture.other_shape, fixture.other_strides)),
         Tensor(output.get(), fixture.output_shape, DataType::kFloat32, device,
                suite_strides(fixture.output_shape, fixture.output_strides)));
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  auto actual_input = fixture.input, actual_output = fixture.initial;
  auto actual_indices = indices;
  nvidia_suite::download(input.get(), actual_input);
  nvidia_suite::download(index.get(), actual_indices);
  nvidia_suite::download(output.get(), actual_output);
  if (actual_indices != indices)
    throw std::runtime_error("provider mutated read-only indices");
  const UnaryCase values{fixture.input, fixture.initial, fixture.expected,
                         fixture.input_shape, fixture.output_shape,
                         fixture.input_strides, fixture.output_strides};
  check_unary_storage(values, actual_input, actual_output);
}
} // namespace infini::ops::testing
