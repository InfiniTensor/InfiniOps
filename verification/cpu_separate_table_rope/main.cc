#include <infini/ops/build_config.h>
#include <infini/ops/contracts/separate_table_rope.h>
#include <infini/ops/testing/cpu_tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include <array>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;

void verify_rounding_and_invalid_position() {
  using Half = infini::rt::Float16;
  const auto half = &Half::FromFloat;
  const Device device(Device::Type::kCpu);
  const Context ctx(device);
  std::array<Half, 4> input{half(1), half(-1), half(1), half(-1)}, output{};
  std::array<Half, 1> sine{half(3.0f / 4096)}, cosine{half(1)};
  std::array<std::int32_t, 2> positions{0, 0};
  const Tensor x(input.data(), {2, 1, 2}, DataType::kFloat16, device);
  const Tensor p(positions.data(), {2}, DataType::kInt32, device);
  const Tensor s(sine.data(), {1, 1}, DataType::kFloat16, device);
  const Tensor c(cosine.data(), {1, 1}, DataType::kFloat16, device);
  const Tensor y(output.data(), {2, 1, 2}, DataType::kFloat16, device);
  const auto modern = [&] { functional::separate_table_rope(ctx, x, p, s, c, y, {true}); };
  const auto verify = [&](const auto &run) {
    run();
    if (output[0].ToFloat() != 1.0f || output[2].ToFloat() != 1.0f)
      throw std::runtime_error("separate-table RoPE changed the fixed half truncation");
    for (auto value : {std::int32_t{-1}, std::int32_t{1}}) {
      positions[1] = value;
      output.fill(half(42));
      bool expected = false;
      try {
        run();
      } catch (const std::invalid_argument &error) {
        expected = std::string_view(error.what()) ==
            (value < 0 ? "SeparateTableRope: negative position" : "SeparateTableRope: position outside tables");
      }
      if (!expected)
        throw std::runtime_error("separate-table RoPE changed the invalid position error");
      for (auto entry : output)
        if (entry.ToFloat() != 42.0f)
          throw std::runtime_error("separate-table RoPE wrote output before rejecting an index");
    }
    positions[1] = 0;
  };
  verify(modern);
  std::cout << "CPU_SEPARATE_TABLE_ROPE_MODERN_ROUNDING_AND_REJECTION_PASS\n";
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto cfg = SeparateTableRope::DefaultConfig(device.type());
  Handle handle;
  auto plan = SeparateTableRope::Make(cfg, x, p, s, c, true, y);
  verify([&] { (*plan)(handle, x, p, s, c, true, y); });
  std::cout << "CPU_SEPARATE_TABLE_ROPE_LEGACY_ROUNDING_AND_REJECTION_PASS\n";
#endif
}
} // namespace

int main() {
  try {
    using namespace infini::ops;
    const auto &registry = sdk::global_registry();
#include "cases.inc"
    verify_rounding_and_invalid_position();
    std::cout << "CPU_SEPARATE_TABLE_ROPE_SHARED_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
