#include <infini/ops/nn/convolution.h>
#include <infini/ops/nn/mul.h>
#include <infini/ops/nn/silu_and_mul.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

using namespace infini::ops;

static void require(bool valid, const char *message) {
  if (!valid) throw std::runtime_error(message);
}

int main() {
  const Device cpu(Device::Type::kCpu);
  const Context ctx(cpu);
  std::int32_t left[2]{}, right[2]{}, product[2]{};
  const Tensor a(left, {2}, DataType::kInt32, cpu);
  const Tensor b(right, {2}, DataType::kInt32, cpu);
  const Tensor out(product, {2}, DataType::kInt32, cpu);
  constexpr auto wrap = nn::IntegerOverflow::Wrap;
  static_assert(std::is_same_v<decltype(nn::prepare_mul(ctx, a, b, out)), sdk::Plan<contracts::Mul>>);
  static_assert(std::is_same_v<decltype(nn::prepare_mul<wrap>(ctx, a, b, out)), sdk::Plan<contracts::MulInteger>>);
  require(contracts::Mul::validate(ctx, {a, b, a}, {}, true).supported, "mul allows exact input alias");
  require(contracts::MulInteger::validate(ctx, {a, b, out}, {}, true).supported, "wrap accepts int32");
  require(!contracts::MulInteger::validate(ctx, {a, b, a}, {}, true), "wrap requires disjoint output");

  std::uint16_t packed[4]{}, reduced[2]{};
  const Tensor x(packed, {1, 4}, DataType::kBFloat16, cpu);
  const Tensor y(reduced, {1, 2}, DataType::kBFloat16, cpu);
  using Mode = nn::SiluArithmetic;
  static_assert(std::is_same_v<decltype(nn::prepare_silu_and_mul(ctx, x, y)),
                               sdk::Plan<contracts::SiluAndMul>>);
  static_assert(std::is_same_v<decltype(nn::prepare_silu_and_mul<Mode::RoundGateExp>(ctx, x, y)),
                               sdk::Plan<contracts::SiluAndMulStaged>>);
  static_assert(std::is_same_v<decltype(nn::prepare_silu_and_mul<Mode::RoundGateSigmoid>(ctx, x, y)),
                               sdk::Plan<contracts::SiluAndMulStagedSigmoid>>);
  require(contracts::SiluAndMulStaged::validate(ctx, {x, y}, {}, true).supported, "exp accepts BF16");
  require(!contracts::SiluAndMulStagedSigmoid::validate(ctx, {x, y}, {}, true), "sigmoid requires FP16");

  const Tensor fp16_x(packed, {1, 4}, DataType::kFloat16, cpu);
  const Tensor fp16_y(reduced, {1, 2}, DataType::kFloat16, cpu);
  require(contracts::SiluAndMulStagedSigmoid::validate(ctx, {fp16_x, fp16_y}, {}, true).supported,
          "sigmoid accepts FP16");

  float image[6]{}, kernel[4]{}, result[2]{};
  const Tensor input(image, {1, 2, 1, 3}, DataType::kFloat32, cpu);
  const Tensor weight(kernel, {2, 1, 1, 2}, DataType::kFloat32, cpu);
  const Tensor output(result, {1, 2, 1, 1}, DataType::kFloat32, cpu);
  static_assert(std::is_same_v<decltype(nn::prepare_mul(ctx, output, 0.5, output)), sdk::Plan<contracts::MulScalar>>);
  const Tensor left_f(image, {2}, DataType::kFloat32, cpu);
  const Tensor right_f(kernel, {2}, DataType::kFloat32, cpu);
  const Tensor out_f(result, {2}, DataType::kFloat32, cpu);
  require(!contracts::MulInteger::validate(ctx, {left_f, right_f, out_f}, {}, true), "wrap excludes float");

  const nn::ConvArgs args{input, weight, std::nullopt, output};
  nn::ConvOptions<2> options{1, 0, std::array<std::int64_t, 2>{1, 2}, 2};
  static_assert(std::is_same_v<decltype(nn::prepare_conv(ctx, args, options)), sdk::Plan<contracts::Convolution>>);
  const auto attrs = options.canonical();
  options.stride = std::array<std::int64_t, 2>{1, 1};
  require(attrs == options.canonical(), "uniform and per-axis stride must canonicalize identically");
  require(contracts::Convolution::validate(ctx, args, attrs, true).supported, "grouped dilated conv2d");
  options.groups = 3;
  require(!contracts::Convolution::validate(ctx, args, options.canonical(), true), "invalid group count");
  require(!contracts::Convolution::validate(ctx, args, nn::ConvOptions<3>{}.canonical(), true), "invalid rank");
}
