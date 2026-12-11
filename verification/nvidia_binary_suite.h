#pragma once
#include <infini/ops/testing/nvidia_unary_suite.h>

namespace infini::ops::testing {

template <class Invoke>
void run_nvidia_binary_case(const BinaryCase &fixture, Invoke invoke) {
  nvidia_suite::check(cudaSetDevice(0));
  const Device device(Device::Type::kNvidia, 0);
  auto input = nvidia_suite::buffer(fixture.input);
  auto other = nvidia_suite::buffer(fixture.other);
  auto output = nvidia_suite::buffer(fixture.initial);
  invoke(Tensor(input.get(), fixture.input_shape, DataType::kFloat32, device,
                suite_strides(fixture.input_shape, fixture.input_strides)),
         Tensor(other.get(), fixture.other_shape, DataType::kFloat32, device,
                suite_strides(fixture.other_shape, fixture.other_strides)),
         Tensor(output.get(), fixture.output_shape, DataType::kFloat32, device,
                suite_strides(fixture.output_shape, fixture.output_strides)));
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  auto actual_input = fixture.input;
  auto actual_other = fixture.other;
  auto actual_output = fixture.initial;
  nvidia_suite::download(input.get(), actual_input);
  nvidia_suite::download(other.get(), actual_other);
  nvidia_suite::download(output.get(), actual_output);
  if (actual_other != fixture.other)
    throw std::runtime_error("provider mutated the right-hand input");
  const UnaryCase values{fixture.input, fixture.initial, fixture.expected,
                         fixture.input_shape, fixture.output_shape,
                         fixture.input_strides, fixture.output_strides};
  check_unary_storage(values, actual_input, actual_output);
}

} // namespace infini::ops::testing
