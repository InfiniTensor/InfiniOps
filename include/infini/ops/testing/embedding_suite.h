#pragma once
#include <infini/ops/testing/binary_suite.h>

#include <cstdint>
#include <limits>
#include <optional>

namespace infini::ops::testing {
template <class Invoke>
void run_embedding_case(const BinaryCase &fixture, std::optional<int64_t> padding_idx,
                        std::optional<double> max_norm, double norm_type,
                        bool scale_grad_by_freq, bool sparse, Invoke invoke) {
  std::vector<int32_t> indices;
  indices.reserve(fixture.input.size());
  for (double value : fixture.input) {
    if (value != std::trunc(value) || value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max())
      throw std::runtime_error("Embedding suite index is not int32");
    indices.push_back(static_cast<int32_t>(value));
  }
  const auto original = indices;
  auto weight = fixture.other;
  auto output = fixture.initial;
  const Device device(Device::Type::kCpu);
  Tensor index_view(indices.data(), fixture.input_shape, DataType::kInt32, device,
                    suite_strides(fixture.input_shape, fixture.input_strides));
  Tensor weight_view(weight.data(), fixture.other_shape, DataType::kFloat32, device,
                     suite_strides(fixture.other_shape, fixture.other_strides));
  Tensor output_view(output.data(), fixture.output_shape, DataType::kFloat32, device,
                     suite_strides(fixture.output_shape, fixture.output_strides));
  invoke(index_view, weight_view, padding_idx, max_norm, norm_type,
         scale_grad_by_freq, sparse, output_view);
  if (indices != original || weight != fixture.other || output != fixture.expected)
    throw std::runtime_error("Embedding gather result or read-only storage differs");
}
} // namespace infini::ops::testing
