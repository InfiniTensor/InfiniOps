#include "../ascend_common/device_fixture.h"

#include <infini/ops/contracts/matmul.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <type_traits>

#include "matmul_fixture.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Contract = contracts::Matmul;
namespace fixture = infini::ops::testing::matmul_fixture;

template <class T>
std::vector<T> values(std::initializer_list<float> numbers, DataType dtype) {
  if constexpr (std::is_same_v<T, float>) {
    return std::vector<float>(numbers);
  } else {
    std::vector<T> encoded;
    const int fraction_bits = dtype == DataType::kFloat16 ? 10 : 7;
    const int exponent_bias = dtype == DataType::kFloat16 ? 15 : 127;
    for (float number : numbers) {
      if (number == 0) {
        encoded.push_back(0);
        continue;
      }
      int exponent = 0;
      const float fraction = std::frexp(std::abs(number), &exponent);
      const int mantissa = static_cast<int>((2 * fraction - 1) * (1 << fraction_bits));
      const auto bits = (number < 0 ? 0x8000 : 0) |
                        ((exponent + exponent_bias - 1) << fraction_bits) | mantissa;
      encoded.push_back(static_cast<T>(bits));
    }
    return encoded;
  }
}

template <class T>
void run(Device device, rt::Stream stream, DataType dtype) {
  Context context(device);
  context.stream = stream;
  const auto first_left = values<T>(fixture::input, dtype);
  const auto first_right = values<T>(fixture::other, dtype);
  const auto second_left = values<T>({1, 1, 0, 0, 1, 1}, dtype);
  const auto second_right = values<T>({1, 2, 3, 4, 5, 6}, dtype);
  const auto untouched = values<T>(fixture::out, dtype);
  Buffer<T> a(stream, first_left), b(stream, first_right), y(stream, untouched);
  Buffer<T> c(stream, second_left), d(stream, second_right), z(stream, untouched);
  const Contract::Args first{a.view(device, fixture::input_shape, dtype),
                            b.view(device, fixture::other_shape, dtype),
                            y.view(device, fixture::out_shape, dtype)};
  const Contract::Args second{c.view(device, fixture::input_shape, dtype),
                             d.view(device, fixture::other_shape, dtype),
                             z.view(device, fixture::out_shape, dtype)};
  const auto &registry = sdk::global_registry();
  require(static_cast<bool>(registry.can_prepare<Contract>(context, first, {})), "matrix Matmul unavailable");
  require(!registry.can_prepare<Contract>(Context(device), first, {}), "accepted a missing stream");
  require(!registry.can_prepare<Contract>(context, first, {true}), "accepted full FP32");
  require(!registry.can_prepare<Contract>(context, {a.view(device, {3}, dtype), first.other,
                                                    y.view(device, {2}, dtype)}, {}),
          "accepted a vector operand");
  require(!registry.can_prepare<Contract>(context, {a.view(device, {1, 2, 3}, dtype), first.other,
                                                    y.view(device, {1, 2, 2}, dtype)}, {}),
          "accepted a batched operand");
  require(!registry.can_prepare<Contract>(context, {a.view(device, {2, 0}, dtype),
                                                    b.view(device, {0, 2}, dtype), first.out}, {}),
          "accepted an empty reduction dimension");
  require(!registry.can_prepare<Contract>(context, {first.input, first.other,
                                                    a.view(device, {2, 2}, dtype)}, {}),
          "accepted aliased output storage");
  auto plan = functional::prepare_matmul(context, first.input, first.other, first.out);
  require(plan.provider_id() == std::string("ascend.aclnn.matmul:") + Contract::hash &&
              !plan.capture_safe(), "unexpected Matmul provider or capture policy");
  plan.call(context, first);
  Stream other_stream;
  Context foreign(device);
  foreign.stream = other_stream.value;
  bool rejected = false;
  try {
    plan.call(foreign, second);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Matmul plan accepted a foreign stream");
  check(rt::StreamSynchronize(other_stream.value), "finish foreign stream check");
  z.compare(untouched);
  plan.call(context, second);
  y.compare(values<T>(fixture::expected, dtype));
  z.compare(values<T>({4, 6, 8, 10}, dtype));
  a.compare(first_left);
  b.compare(first_right);
  c.compare(second_left);
  d.compare(second_right);
  std::cout << "PASS matrix Matmul, including address rebinding, dtype=" << int(dtype) << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass the physical device index");
    const auto device = select_device(std::stoi(argv[1]));
    Stream stream;
    run<float>(device, stream.value, DataType::kFloat32);
    run<std::uint16_t>(device, stream.value, DataType::kFloat16);
    run<std::uint16_t>(device, stream.value, DataType::kBFloat16);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
