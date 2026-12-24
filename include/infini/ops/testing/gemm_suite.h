#pragma once
#include <infini/ops/testing/binary_suite.h>

#include <optional>

namespace infini::ops::testing {
template <class Invoke>
void run_matrix_case(const BinaryCase &fixture, Invoke invoke) {
  auto a = fixture.input;
  auto b = fixture.other;
  auto output = fixture.initial;
  const Device device(Device::Type::kCpu);
  const Tensor left(a.data(), fixture.input_shape, DataType::kFloat32, device,
                    suite_strides(fixture.input_shape, fixture.input_strides));
  const Tensor right(b.data(), fixture.other_shape, DataType::kFloat32, device,
                     suite_strides(fixture.other_shape, fixture.other_strides));
  const Tensor out(output.data(), fixture.output_shape, DataType::kFloat32, device,
                   suite_strides(fixture.output_shape, fixture.output_strides));
  invoke(left, right, out);
  if (a != fixture.input || b != fixture.other || output != fixture.expected)
    throw std::runtime_error("GEMM result or read-only storage differs from the golden case");
}

template <class Invoke>
void run_gemm_case(const BinaryCase &fixture, std::optional<float> alpha,
                   std::optional<int> trans_a, std::optional<int> trans_b,
                   bool full_fp32, bool allow_reduced_precision_reduction,
                   bool allow_split_k, Invoke invoke) {
  run_matrix_case(fixture, [&](const Tensor &a, const Tensor &b, const Tensor &out) {
    invoke(a, b, alpha, trans_a, trans_b, full_fp32,
           allow_reduced_precision_reduction, allow_split_k, out);
  });
}

template <class Invoke>
void run_gemm_accumulate_case(const BinaryCase &fixture, float alpha, float beta,
                              bool trans_a, bool trans_b, Invoke invoke) {
  run_matrix_case(fixture, [&](const Tensor &a, const Tensor &b, const Tensor &out) {
    invoke(a, b, alpha, beta, trans_a, trans_b, out);
  });
}
} // namespace infini::ops::testing
