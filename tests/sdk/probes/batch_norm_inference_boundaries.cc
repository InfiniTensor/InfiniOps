#include <infini/ops/contracts/batch_norm_inference.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
  using namespace infini::ops;
  using Contract = contracts::BatchNormInference;
  const Device cpu(Device::Type::kCpu, 0);
  const Context ctx(cpu);
  std::array<float, 2> values{3, 5}, result{-99, -99};
  float mean = 1, variance = 4, new_variance = 1;
  const Tensor input(values.data(), {1, 1, 2}, DataType::kFloat32, cpu);
  const Tensor out(result.data(), {1, 1, 2}, DataType::kFloat32, cpu);
  const auto parameter = [&](float *address) {
    return Tensor(address, {1}, DataType::kFloat32, cpu);
  };
  const Contract::Args args{input, parameter(&mean), parameter(&variance), out};
  Contract::Attrs attrs;
  attrs.epsilon = 0.0;
  auto plan = functional::prepare_batch_norm_inference_args(ctx, args, attrs);
  plan.run(ctx, args);
  if (result != std::array<float, 2>{1, 2})
    throw std::runtime_error("running statistics produced an unexpected output");
  mean = 3;
  plan.run(ctx, {input, parameter(&mean), parameter(&new_variance), out});
  if (result != std::array<float, 2>{0, 2})
    throw std::runtime_error("a prepared plan did not read the rebound running statistics");

  values[0] = -0.0F;
  mean = 0.0F;
  plan.run(ctx, {input, parameter(&mean), parameter(&new_variance), out});
  if (result[0] != 0 || !std::signbit(result[0]))
    throw std::runtime_error("missing affine parameters must preserve negative zero");

  values[0] = 1.0F;
  new_variance = -0.0F;
  attrs.epsilon = -0.0;
  functional::batch_norm_inference_args(ctx, {input, parameter(&mean), parameter(&new_variance), out}, attrs);
  if (!std::isinf(result[0]) || std::signbit(result[0]))
    throw std::runtime_error("zero variance and epsilon must give a positive-zero divisor");

  result = {-99, -99};
  bool rejected_alias = false;
  try {
    plan.run(ctx, {input, parameter(result.data()), parameter(&variance), out});
  } catch (const std::invalid_argument &error) {
    rejected_alias = std::string_view(error.what()) == "unary input and output storage overlap";
  }
  attrs.epsilon = -1.0;
  if (!rejected_alias || functional::can_prepare_batch_norm_inference(ctx, args, attrs) ||
      result != std::array<float, 2>{-99, -99})
    throw std::runtime_error("invalid BatchNormInference binding was not rejected before writes");
  std::cout << "BATCH_NORM_INFERENCE_BOUNDARIES_PASSED\n";
}
