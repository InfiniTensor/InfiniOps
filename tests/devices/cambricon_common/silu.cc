// Link with a next SDK containing cambricon/bang/activations.
#include "device.h"
#include <infini/ops/contracts/silu.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Contract = contracts::Silu;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
const Device device(Device::Type::kCambricon, 0);

void compare(std::size_t count) {
  // Short contiguous blocks use the original dense vector path. Keep
  // their exact NaN, signed zero and subnormal results as the reference.
  std::vector<Word> values(count + 2, 0x56ac);
  for (std::size_t i = 0; i < count; ++i)
    values[i + 1] = Word(i * 40503u + (i >> 16));
  values[1] = 0x3f80;
  Buffer input(values.size() * 2), reference(input.bytes), output(input.bytes);
  input.put(values);
  reference.put(values);
  output.put(values);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  auto view = [](Buffer &buffer, std::size_t i, std::size_t n) {
    return Tensor(static_cast<Word *>(buffer.data) + i + 1, {n}, bf16, device);
  };
  constexpr std::size_t step = 1u << 18;
  for (std::size_t i = 0; i < count; i += step) {
    const auto n = std::min(step, count - i);
    Contract::Args args{view(input, i, n), view(reference, i, n)};
    auto small = registry.prepare<Contract>(ctx, args, {});
    small.run(ctx, args);
  }
  check(cnrtQueueSync(first.value));
  const auto expected = reference.get<Word>();
  require(expected[1] == 0x3f3b, "incorrect SiLU at one");
  require(expected.front() == values.front() && expected.back() == values.back(), "guard modified");

  auto x = view(input, 0, count), y = view(output, 0, count);
  auto plan = registry.prepare<Contract>(ctx, {x, y}, {});
  require(plan.provider_id() == std::string("pilot.cambricon.silu.0:") + Contract::hash &&
              !plan.workspace_size_in_bytes(), "unexpected SiLU plan");
  plan.run(ctx, {x, y});
  check(cnrtQueueSync(first.value));
  require(input.get<Word>() == values && output.get<Word>() == expected, "out-of-place mismatch");
  ctx.stream = second.value;
  plan.run(ctx, {x, x});
  check(cnrtQueueSync(second.value));
  require(input.get<Word>() == expected, "in-place mismatch");
}
} // namespace

int main() {
  cambricon_test::use_isolated_card();
  for (auto n : {1048575, 1048576, 1048640, 330 * 12288, 340 * 17408})
    compare(n);
  std::cout << "BF16 SiLU passed\n";
}
