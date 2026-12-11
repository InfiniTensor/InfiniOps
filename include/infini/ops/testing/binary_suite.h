#pragma once
#include <infini/ops/provider_sdk.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace infini::ops::testing {
struct BinaryCase {
  std::vector<float> input, other, initial, expected;
  Tensor::Shape input_shape, other_shape, output_shape;
  Tensor::Strides input_strides, other_strides, output_strides;
};
inline Tensor::Strides suite_strides(const Tensor::Shape &shape,
                                     Tensor::Strides strides) {
  if (!strides.empty() || shape.empty())
    return strides;
  strides.resize(shape.size());
  std::ptrdiff_t current = 1;
  for (std::size_t i = shape.size(); i > 0; --i) {
    strides[i - 1] = current;
    current *= static_cast<std::ptrdiff_t>(shape[i - 1]);
  }
  return strides;
}

// This component supplies data/calling/checking, never the numerical oracle.
// Golden values belong to each contract's separate public suite definition.
template <class Invoke>
void run_binary_storage_case(const BinaryCase &fixture, Invoke invoke) {
  auto input = fixture.input, other = fixture.other, output = fixture.initial;
  const Device device(Device::Type::kCpu);
  Tensor a(input.data(), fixture.input_shape, DataType::kFloat32, device,
           suite_strides(fixture.input_shape, fixture.input_strides));
  Tensor b(other.data(), fixture.other_shape, DataType::kFloat32, device,
           suite_strides(fixture.other_shape, fixture.other_strides));
  Tensor out(output.data(), fixture.output_shape, DataType::kFloat32, device,
             suite_strides(fixture.output_shape, fixture.output_strides));
  invoke(a, b, out);
  if (input != fixture.input || other != fixture.other)
    throw std::runtime_error("provider mutated a read-only input");
  if (output.size() != fixture.expected.size())
    throw std::runtime_error("public suite output cardinality changed");
  for (std::size_t i = 0; i < output.size(); ++i)
    if (!std::isfinite(output[i]) ||
        std::abs(output[i] - fixture.expected[i]) > 1e-6f)
      throw std::runtime_error("independent public golden mismatch");
}

template <class Attr, class Invoke>
void run_binary_storage_case(const BinaryCase &fixture, Attr attr, Invoke invoke) {
  run_binary_storage_case(fixture, [&](const Tensor &a, const Tensor &b, const Tensor &out) {
    invoke(a, b, attr, out);
  });
}

template <class Contract, class Functional>
void run_binary_case(const sdk::Registry &registry, const BinaryCase &fixture,
                     const typename Contract::Attrs &attrs,
                     Functional functional) {
  const auto providers = registry.provider_ids<Contract>();
  if (providers.empty())
    throw std::runtime_error("public suite has no provider");
  for (std::size_t index = 0; index <= providers.size(); ++index) {
    run_binary_storage_case(fixture, [&](const Tensor &a, const Tensor &b, const Tensor &out) {
      Context context(a.device());
      if (index < providers.size()) {
        auto plan = registry.prepare<Contract>(context, {a, b, out}, attrs,
                                               Policy{providers[index]});
        plan.call(context, {a, b, out});
      } else {
        functional(context, a, b, out, attrs);
      }
    });
  }
}
} // namespace infini::ops::testing
