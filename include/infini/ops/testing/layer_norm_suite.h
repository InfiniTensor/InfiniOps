#pragma once
#include <infini/ops/testing/nvidia_unary_suite.h>

namespace infini::ops::testing {
struct LayerNormCase {
  std::vector<float> input, weight, bias, initial, expected;
  Tensor::Shape input_shape, weight_shape, bias_shape, output_shape;
  Tensor::Strides input_strides, weight_strides, bias_strides, output_strides;
  bool bias_present;
};

template <class Invoke>
void run_nvidia_layer_norm_case(const LayerNormCase &fixture, float eps, Invoke invoke) {
  nvidia_suite::check(cudaSetDevice(0));
  const Device device(Device::Type::kNvidia, 0);
  auto input = nvidia_suite::buffer(fixture.input);
  auto weight = nvidia_suite::buffer(fixture.weight);
  auto output = nvidia_suite::buffer(fixture.initial);
  std::optional<decltype(nvidia_suite::buffer(fixture.bias))> bias;
  std::optional<Tensor> bias_view;
  if (fixture.bias_present) {
    bias.emplace(nvidia_suite::buffer(fixture.bias));
    bias_view.emplace(bias->get(), fixture.bias_shape, DataType::kFloat32, device,
                       suite_strides(fixture.bias_shape, fixture.bias_strides));
  }
  invoke(Tensor(input.get(), fixture.input_shape, DataType::kFloat32, device,
                suite_strides(fixture.input_shape, fixture.input_strides)),
         Tensor(weight.get(), fixture.weight_shape, DataType::kFloat32, device,
                suite_strides(fixture.weight_shape, fixture.weight_strides)),
         bias_view, eps,
         Tensor(output.get(), fixture.output_shape, DataType::kFloat32, device,
                suite_strides(fixture.output_shape, fixture.output_strides)));
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  auto actual_input = fixture.input, actual_output = fixture.initial;
  auto actual_weight = fixture.weight, actual_bias = fixture.bias;
  nvidia_suite::download(input.get(), actual_input);
  nvidia_suite::download(weight.get(), actual_weight);
  nvidia_suite::download(output.get(), actual_output);
  if (bias)
    nvidia_suite::download(bias->get(), actual_bias);
  if (actual_weight != fixture.weight || actual_bias != fixture.bias)
    throw std::runtime_error("LayerNorm mutated a read-only parameter");
  const UnaryCase values{fixture.input, fixture.initial, fixture.expected,
                         fixture.input_shape, fixture.output_shape,
                         fixture.input_strides, fixture.output_strides};
  check_unary_storage(values, actual_input, actual_output);
}
} // namespace infini::ops::testing
