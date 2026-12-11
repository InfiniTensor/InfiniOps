#include <infini/ops/contracts/max_pool2d.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace infini::ops;
using Contract = contracts::MaxPool2d;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device cpu(Device::Type::kCpu, 0);
  const Context context(cpu);
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto inf = std::numeric_limits<float>::infinity();
  std::array<float, 4> source{nan, 1, nan, 4};
  alignas(std::int64_t) std::array<float, 2> destination{-99, -99};
  std::int64_t index = -99;
  const Tensor input(source.data(), {1, 1, 4}, DataType::kFloat32, cpu);
  const Tensor out(destination.data(), {1, 1, 1}, DataType::kFloat32, cpu);
  const Tensor indices(&index, {1, 1, 1}, DataType::kInt64, cpu);
  Contract::Attrs attrs;
  attrs.kernel = {1, 4};
  auto plan = functional::prepare_max_pool2d(context, input, out, indices, attrs);
  require(plan.provider_id() == "builtin.cpu.max_pool2d.f32", "unexpected pool provider");
  plan.run(context, {input, out, indices});
  require(std::isnan(destination[0]) && index == 2, "the last NaN must win");

  std::array<float, 4> ties{-inf, -inf, -inf, -inf};
  const Tensor rebound_input(ties.data(), {1, 1, 4}, DataType::kFloat32, cpu);
  plan.run(context, {rebound_input, out, indices});
  require(destination[0] == -inf && index == 0, "negative-infinity ties must select the first sample");

  attrs.kernel = {2, 2};
  attrs.padding = {1, 1};
  attrs.dilation = {2, 2};
  float single = 5;
  const Tensor small(&single, {1, 1, 1}, DataType::kFloat32, cpu);
  auto empty_plan = functional::prepare_max_pool2d(context, small, out, indices, attrs);
  empty_plan.run(context, {small, out, indices});
  require(destination[0] == -inf && index == -1, "an empty dilation window must use the public sentinel");

  destination[0] = -99;
  index = -99;
  const Tensor aliased_indices(destination.data(), {1, 1, 1}, DataType::kInt64, cpu);
  const auto require_rejected_before_write = [&](const Contract::Args &args, std::string_view reason) {
    try {
      empty_plan.run(context, args);
    } catch (const std::invalid_argument &error) {
      require(error.what() == reason, "unexpected prepared pooling rejection");
      require(destination[0] == -99 && destination[1] == -99 && index == -99,
              "a rejected pooling launch must preserve both output buffers");
      return;
    }
    throw std::runtime_error("a bad binding reached prepared pooling execution");
  };
  require_rejected_before_write({small, out, aliased_indices}, "unary input and output storage overlap");
  require_rejected_before_write({small, out, std::nullopt}, "prepared tensor metadata changed");
  std::cout << "MAX_POOL2D_BOUNDARIES_PASSED\n";
}
