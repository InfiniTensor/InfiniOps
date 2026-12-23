#include "device.h"

#ifndef TEST_GEMM_MODERN_ONLY
#include <infini/ops.h>
#endif
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <optional>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

struct Problem {
  std::size_t batches, rows, columns, depth;

  Tensor::Shape shape(std::size_t height, std::size_t width) const {
    if (batches == 1)
      return {height, width};
    return {batches, height, width};
  }
};

struct Matrices {
  Matrices(Device device, const Problem &problem, float lhs)
      : input(problem.batches * problem.rows * problem.depth * sizeof(float)),
        weight(problem.batches * problem.depth * problem.columns * sizeof(float)),
        output(problem.batches * problem.rows * problem.columns * sizeof(float)),
        a(input.data, problem.shape(problem.rows, problem.depth), DataType::kFloat32, device),
        b(weight.data, problem.shape(problem.depth, problem.columns), DataType::kFloat32, device),
        y(output.data, problem.shape(problem.rows, problem.columns), DataType::kFloat32, device),
        input_value(lhs), product(lhs * 0.25f * static_cast<float>(problem.depth)) {
    std::vector<float> input_values(a.numel(), input_value);
    std::vector<float> weight_values(b.numel(), 0.25f);
    input.put(input_values);
    weight.put(weight_values);
  }

  void poison() {
    std::vector<float> sentinels(y.numel(), -100.f);
    output.put(sentinels);
  }

  void verify(const Queue &queue, float alpha = 1.f) const {
    check(cnrtQueueSync(queue.value));
    require(output.get<float>() == std::vector<float>(y.numel(), product * alpha),
            "GEMM output differs from the independent product");
  }

  void verify_inputs() const {
    require(input.get<float>() == std::vector<float>(a.numel(), input_value),
            "GEMM wrote to its left operand");
    require(weight.get<float>() == std::vector<float>(b.numel(), 0.25f),
            "GEMM wrote to its right operand");
  }

  Buffer input, weight, output;
  Tensor a, b, y;
  float input_value, product;
};

void run(Device device, const Problem &problem) {
  Matrices first(device, problem, 0.125f);
  Matrices rebound(device, problem, 0.25f);
  Queue first_queue, rebound_queue;

  Context context(device);
  context.stream = first_queue.value;
  const contracts::Gemm::Args args{first.a, first.b, first.y};
  functional::GemmAttrs full;
  full.full_fp32 = true;
  require(!functional::can_prepare_gemm(context, args, full),
          "typed Cambricon GEMM admitted FullFp32");
  auto plan = functional::prepare_gemm(context, first.a, first.b, first.y, {});
  const auto bytes = plan.workspace_size_in_bytes();
  require(!plan.capture_safe(), "typed GEMM capture eligibility changed");
  Buffer caller_workspace(std::max<std::size_t>(bytes, 4096));

#ifndef TEST_GEMM_MODERN_ONLY
  GemmConfig config{GemmConfig::Fp32Precision::DefaultFast};
  config.set_implementation_index(0);
  require(Gemm::CanMake(config, first.a, first.b, first.y), "expected legacy GEMM slot 0");
  auto prepared = Gemm::Make(config, first.a, first.b, first.y);
  require(prepared->workspace_size_in_bytes() == bytes, "typed and legacy workspace differ");
  require(prepared->workspace_size_in_bytes() == bytes, "legacy workspace size drifted");
  require(!prepared->capture_safe(), "legacy GEMM capture eligibility changed");

  Handle default_workspace;
  default_workspace.set_stream(first_queue.value);
  auto explicit_workspace = default_workspace.Clone();
  explicit_workspace->set_stream(rebound_queue.value);
  explicit_workspace->set_workspace(caller_workspace.data);
  explicit_workspace->set_workspace_size_in_bytes(caller_workspace.bytes);

  first.poison();
  (*prepared)(default_workspace, first.a, first.b, first.y);
  first.verify(first_queue);
  rebound.poison();
  (*prepared)(*explicit_workspace, rebound.a, rebound.b, rebound.y);
  rebound.verify(rebound_queue);
  first.poison();
  (*prepared)(default_workspace, first.a, first.b, first.y);
  first.verify(first_queue);

  rebound.poison();
  Gemm::Call(*explicit_workspace, config, rebound.a, rebound.b, std::nullopt,
             std::optional<float>{2.f}, std::optional<float>{3.f}, std::nullopt, std::nullopt, rebound.y);
  rebound.verify(rebound_queue, 2.f);
#endif

  context.workspace = caller_workspace.data;
  context.workspace_size_in_bytes = caller_workspace.bytes;
  first.poison();
  plan.run(context, {first.a, first.b, first.y});
  first.verify(first_queue);
  context.stream = rebound_queue.value;
  rebound.poison();
  plan.run(context, {rebound.a, rebound.b, rebound.y});
  rebound.verify(rebound_queue);
  first.verify_inputs();
  rebound.verify_inputs();

  std::cout << "GEMM_WORKSPACE " << problem.batches << ' ' << problem.rows << ' '
            << problem.columns << ' ' << problem.depth << ' ' << bytes << '\n';
}

void run_half_precision(Device device, DataType dtype, std::uint16_t left,
                        std::uint16_t right, std::uint16_t product) {
  using Word = std::uint16_t;
  constexpr std::size_t width = 32;
  const Tensor::Shape shape{width, width};
  std::vector<Word> left_values(width * width, left), right_values(width * width, right);
  std::vector<Word> poison(width * width, 0), expected(width * width, product);
  Buffer a(left_values.size() * sizeof(Word)), b(right_values.size() * sizeof(Word)),
      y(expected.size() * sizeof(Word));
  a.put(left_values);
  b.put(right_values);
  y.put(poison);
  const Tensor input(a.data, shape, dtype, device), weight(b.data, shape, dtype, device),
      output(y.data, shape, dtype, device);
  Queue queue;
  Context context(device);
  context.stream = queue.value;
  auto plan = functional::prepare_gemm(context, input, weight, output);
  Buffer workspace(plan.workspace_size_in_bytes());
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;
  plan.run(context, {input, weight, output});
  check(cnrtQueueSync(queue.value));
  require(y.get<Word>() == expected, "typed 16-bit GEMM result differs");

#ifndef TEST_GEMM_MODERN_ONLY
  y.put(poison);
  Handle handle;
  handle.set_stream(queue.value);
  Gemm::Call(handle, Gemm::DefaultConfig(device.type()), input, weight, output);
  check(cnrtQueueSync(queue.value));
  require(y.get<Word>() == expected, "legacy 16-bit GEMM result differs");
#endif
  require(a.get<Word>() == left_values && b.get<Word>() == right_values,
          "16-bit GEMM modified an input");
  std::cout << "GEMM_16BIT " << static_cast<int>(dtype) << '\n';
}
} // namespace

int main() {
  try {
    use_isolated_card();
    const Device device(Device::Type::kCambricon, 0);
    constexpr std::array<Problem, 5> problems{{{1, 1, 256, 256}, {1, 7, 768, 256},
        {4, 32, 64, 128}, {1, 1, 128, 16384}, {1, 128, 128, 4096}}};
    for (const auto &problem : problems)
      run(device, problem);
    run_half_precision(device, DataType::kFloat16, 0x3000, 0x3400, 0x3c00);
    run_half_precision(device, DataType::kBFloat16, 0x3e00, 0x3e80, 0x3f80);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
