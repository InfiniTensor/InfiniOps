#pragma once

#include "../nvidia_component.h"

namespace infini::ops::verification::cuda_fixture {

struct UnaryStorage {
  const std::vector<float> initial;
  Buffer input, moved_input, out, moved_out;

  explicit UnaryStorage(const std::vector<float> &values)
      : initial(values.size(), -37.F), input(values), moved_input(values),
        out(initial), moved_out(initial) {}

  static Tensor view(const Buffer &buffer, Device device) {
    return Tensor(buffer.data.get(), {2, 2}, DataType::kFloat32, device, {3, 1});
  }
};

template <class Invoke>
void verify_reduced_bits(const Context &context, DataType dtype,
                         const std::vector<std::uint16_t> &values,
                         const std::vector<std::uint16_t> &expected,
                         const char *message, Invoke invoke) {
  auto input = testing::nvidia_suite::buffer(values);
  auto output = testing::nvidia_suite::buffer(std::vector<std::uint16_t>(values.size(), 0x5555));
  const Tensor x(input.get(), {values.size()}, dtype, context.device);
  const Tensor y(output.get(), {values.size()}, dtype, context.device);
  invoke(x, y);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint16_t> result(values.size());
  testing::nvidia_suite::download(output.get(), result);
  require(result == expected, message);
}

} // namespace infini::ops::verification::cuda_fixture
