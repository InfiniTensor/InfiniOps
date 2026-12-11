#pragma once
#include <infini/ops/testing/binary_suite.h>

namespace infini::ops::testing {
struct OutputCase {
  std::vector<float> initial, expected;
  Tensor::Shape shape;
  Tensor::Strides strides;
};

template <class Attribute, class Invoke>
void run_output_case(const OutputCase &fixture, Attribute attr, Invoke invoke) {
  auto output = fixture.initial;
  const Tensor view(output.data(), fixture.shape, DataType::kFloat32,
                    Device(Device::Type::kCpu),
                    suite_strides(fixture.shape, fixture.strides));
  invoke(attr, view);
  if (output != fixture.expected)
    throw std::runtime_error("independent output golden mismatch");
}
} // namespace infini::ops::testing
