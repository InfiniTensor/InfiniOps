#pragma once
#include <infini/ops/testing/unary_suite.h>

#include <cuda_runtime_api.h>

#include <limits>
#include <memory>
#include <optional>

namespace infini::ops::testing {
namespace nvidia_suite {
inline void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
auto buffer(const std::vector<T> &data) {
  void *pointer = nullptr;
  const auto bytes = data.size() * sizeof(T);
  check(cudaMalloc(&pointer, bytes ? bytes : sizeof(T)));
  std::unique_ptr<void, decltype(&cudaFree)> allocation(pointer, cudaFree);
  if (bytes)
    check(cudaMemcpy(pointer, data.data(), bytes, cudaMemcpyHostToDevice));
  return allocation;
}

template <class T>
void download(const void *source, std::vector<T> &data) {
  if (!data.empty())
    check(cudaMemcpy(data.data(), source, data.size() * sizeof(T),
                     cudaMemcpyDeviceToHost));
}
} // namespace nvidia_suite

template <class Output, DataType OutputType, class Invoke>
void run_nvidia_unary_storage_case(const UnaryCase &fixture, Invoke invoke) {
  nvidia_suite::check(cudaSetDevice(0));
  const Device device(Device::Type::kNvidia, 0);
  auto input = nvidia_suite::buffer(fixture.input);
  if constexpr (std::is_integral_v<Output>) {
    const auto limit = std::ldexp(1.0, std::numeric_limits<Output>::digits);
    for (const auto &values : {&fixture.initial, &fixture.expected})
      for (const float value : *values)
        if (value != std::trunc(value) || value < -limit || value >= limit)
          throw std::runtime_error("index suite data must fit the output dtype");
  }
  std::vector<Output> actual_output(fixture.initial.begin(), fixture.initial.end());
  auto output = nvidia_suite::buffer(actual_output);
  invoke(Tensor(input.get(), fixture.input_shape, DataType::kFloat32, device,
                suite_strides(fixture.input_shape, fixture.input_strides)),
         Tensor(output.get(), fixture.output_shape, OutputType, device,
                suite_strides(fixture.output_shape, fixture.output_strides)));
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  std::vector<float> actual_input(fixture.input.size());
  nvidia_suite::download(input.get(), actual_input);
  nvidia_suite::download(output.get(), actual_output);
  check_unary_storage(fixture, actual_input, actual_output);
}

template <class Invoke>
void run_nvidia_unary_case(const UnaryCase &fixture, Invoke invoke) {
  run_nvidia_unary_storage_case<float, DataType::kFloat32>(fixture, invoke);
}

template <class Attribute, class Invoke>
void run_nvidia_unary_case(const UnaryCase &fixture, Attribute attr, Invoke invoke) {
  run_nvidia_unary_case(fixture, [&](const Tensor &input, const Tensor &out) {
    invoke(input, attr, out);
  });
}

template <class Invoke>
void run_nvidia_sum_case(const UnaryCase &fixture,
                         std::optional<std::vector<std::int64_t>> axes,
                         bool keepdim, Invoke invoke) {
  run_nvidia_unary_case(fixture, [&](const Tensor &input, const Tensor &out) {
    invoke(input, axes, keepdim, out);
  });
}

template <class Invoke>
void run_nvidia_index_reduction_case(const UnaryCase &fixture,
                                     std::optional<std::int64_t> axis,
                                     bool keepdim, Invoke invoke) {
  run_nvidia_unary_storage_case<std::int64_t, DataType::kInt64>(
      fixture, [&](const Tensor &input, const Tensor &out) {
        invoke(input, axis, keepdim, out);
      });
}
} // namespace infini::ops::testing
