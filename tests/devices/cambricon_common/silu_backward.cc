// Link with a next SDK containing cambricon/cnnl/pointwise_ops.
#include "device.h"
#include <infini/ops/contracts/silu_backward.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Contract = contracts::SiluBackward;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
const Device device(Device::Type::kCambricon, 0);

// Reuse the explicit FP32 promotion path in small blocks to check the
// single-call path, including all BF16 input encodings and an odd tail.
void compare(std::size_t count) {
  std::vector<Word> x(count + 2), dy(count + 2), initial(count + 2, 0x4a21);
  for (std::size_t i = 0; i < count; ++i) {
    x[i + 1] = Word(i);
    dy[i + 1] = Word(i * 40503u + 133u);
  }
  x.back() = dy.back() = 0;
  dy[1] = 0x4000;
  Buffer input(x.size() * 2), grad(input.bytes), reference(input.bytes), output(input.bytes);
  input.put(x);
  grad.put(dy);
  reference.put(initial);
  output.put(initial);
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  const auto &registry = sdk::global_registry();
  auto run = [&](Buffer &out, std::size_t start, std::size_t size) {
    auto view = [&](Buffer &buffer) {
      return Tensor(static_cast<Word *>(buffer.data) + start + 1, {size}, bf16, device);
    };
    Contract::Args args{view(grad), view(input), view(out)};
    auto plan = registry.prepare<Contract>(ctx, args, {});
    require(plan.provider_id() == std::string("cambricon.cnnl.silu_backward:") + Contract::hash,
            "unexpected SiLU backward provider");
    if (size < 4096)
      require(plan.workspace_size_in_bytes() == 3 * ((4 * size + 255) / 256 * 256),
              "missing promotion buffers");
    Buffer workspace(plan.workspace_size_in_bytes());
    ctx.workspace = workspace.data;
    ctx.workspace_size_in_bytes = workspace.bytes;
    plan.run(ctx, args);
    check(cnrtQueueSync(queue.value));
    ctx.workspace = nullptr;
    ctx.workspace_size_in_bytes = 0;
  };
  constexpr std::size_t step = 2048;
  for (std::size_t i = 0; i < count; i += step)
    run(reference, i, std::min(step, count - i));
  run(output, 0, count);
  const auto actual = output.get<Word>();
  require(actual == reference.get<Word>(), "BF16 gradient mismatch");
  require(actual[1] == 0x3f80, "expected dy / 2 at zero");
  require(actual.front() == initial.front() && actual.back() == initial.back(), "overwrote padding");
  require(input.get<Word>() == x && grad.get<Word>() == dy, "input modified");
}
} // namespace

int main() {
  cambricon_test::use_isolated_card();
  compare(4096);
  compare(65537);
  std::cout << "BF16 SiLU backward passed\n";
}
