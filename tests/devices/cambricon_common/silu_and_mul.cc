// Build against a Cambricon SDK with cambricon/bang/silu_and_mul.
#include "device.h"
#include <infini/ops/contracts/silu_and_mul.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0x56ac;
const Device device(Device::Type::kCambricon, 0);

// Repack the same operands into narrow rows for the scalar reference.
// Include offsets, gaps between rows and holes between output elements.
std::vector<Word> run(std::size_t rows, std::size_t width, int xs, int ys, int pad) {
  const auto xp = std::ptrdiff_t(2 * width * xs + pad);
  const auto yp = std::ptrdiff_t(width * ys + pad);
  std::vector<Word> input(rows * xp + 2, guard), initial(rows * yp + 2, guard);
  for (std::size_t i = 0; i < rows * width; ++i) {
    const auto k = 1 + (i / width) * xp + (i % width) * xs;
    // Enumerate all BF16 encodings including signed zeros and NaN payloads.
    input[k] = i == 0 ? 0x3f80 : Word(i - 1);
    input[k + width * xs] = i == 0 ? 0x3f8e : Word(i * 40503u + 133u);
  }
  Buffer a(input.size() * sizeof(Word)), b(initial.size() * sizeof(Word));
  a.put(input);
  b.put(initial);
  Tensor x(static_cast<Word *>(a.data) + 1, {rows, 2 * width}, bf16, device, {xp, xs});
  Tensor y(static_cast<Word *>(b.data) + 1, {rows, width}, bf16, device, {yp, ys});
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(ctx, {x, y}, {});
  require(plan.provider_id() == std::string("pilot.cambricon.silu_and_mul.fp32:") + Contract::hash,
          "unexpected packed provider");
  require(!registry.can_prepare<Contract>(ctx, {x, Tensor(x.data(), y.shape(), bf16, device)}, {}),
          "aliased output accepted");
  Buffer workspace(plan.workspace_size_in_bytes());
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;
  plan.run(ctx, {x, y});
  check(cnrtQueueSync(queue.value));
  require(a.get<Word>() == input, "input modified");
  const auto output = b.get<Word>();
  std::vector<Word> logical(rows * width);
  for (std::size_t i = 0; i < logical.size(); ++i) {
    const auto k = 1 + (i / width) * yp + (i % width) * ys;
    logical[i] = initial[k] = output[k];
  }
  require(output == initial, "overwrote padding");
  // SiLU(1) * 1.109375 rounds once to 0.8125, unlike staged BF16.
  require(logical.front() == 0x3f50, "incorrect storage rounding");
  return logical;
}

// Exercise independent batch, row and lane strides. Reuse a prepared plan
// on a second queue with different addresses, offsets, operands and workspace.
void rebind(const std::vector<Word> &reference, bool dense) {
  constexpr std::ptrdiff_t rows = 128, width = 4304;
  const std::ptrdiff_t xs = dense ? 1 : 2, ys = dense ? 1 : 3;
  const auto xp = 2 * width * xs + (dense ? 0 : 17);
  const auto yp = width * ys + (dense ? 0 : 7);
  const auto xb = rows * xp + (dense ? 0 : 23);
  const auto yb = rows * yp + (dense ? 0 : 11);
  const auto bytes_in = sizeof(Word) * (2 * xb + 4);
  Buffer inputs[2] = {Buffer(bytes_in), Buffer(bytes_in)};
  const auto bytes_out = sizeof(Word) * (2 * yb + 4);
  Buffer outputs[2] = {Buffer(bytes_out), Buffer(bytes_out)};
  Queue queues[2];
  auto args = [&](int k) -> Contract::Args {
    return {Tensor(static_cast<Word *>(inputs[k].data) + k, {2, rows, 2 * width},
                   bf16, device, {xb, xp, xs}),
            Tensor(static_cast<Word *>(outputs[k].data) + 3 * k, {2, rows, width},
                   bf16, device, {yb, yp, ys})};
  };
  Context ctx(device);
  ctx.stream = queues[0].value;
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(ctx, args(0), {});
  for (int k : {0, 1}) {
    auto a = args(k);
    ctx.stream = queues[k].value;
    Buffer workspace(plan.workspace_size_in_bytes());
    ctx.workspace = workspace.data;
    ctx.workspace_size_in_bytes = workspace.bytes;
    std::vector<Word> input(2 * xb + 4, guard), expected(2 * yb + 4, guard);
    outputs[k].put(expected);
    for (std::size_t i = 0; i < reference.size(); ++i) {
      const auto batch = i / (rows * width), row = i / width % rows, col = i % width;
      const auto j = k ? reference.size() - 1 - i : i;
      const auto gate = k + batch * xb + row * xp + col * xs;
      input[gate] = j == 0 ? 0x3f80 : Word(j - 1);
      input[gate + width * xs] = j == 0 ? 0x3f8e : Word(j * 40503u + 133u);
      expected[3 * k + batch * yb + row * yp + col * ys] = reference[j];
    }
    inputs[k].put(input);
    Tensor alias(static_cast<Word *>(inputs[k].data) + k + width * xs,
                 a.out.shape(), bf16, device, a.out.strides());
    require(!registry.can_prepare<Contract>(ctx, {a.input, alias}, {}), "up alias accepted");
    require(!plan.run_if_supported(ctx, {a.input, alias}, {}), "rebound up alias accepted");
    if (workspace.bytes) {
      auto short_ctx = ctx;
      --short_ctx.workspace_size_in_bytes;
      require(!plan.run_if_supported(short_ctx, a, {}), "short workspace accepted");
    }
    Tensor overlap(a.out.data(), {2, rows, width}, bf16, device, {yb, 1, 1});
    require(!registry.can_prepare<Contract>(ctx, {a.input, overlap}, {}), "overlap accepted");
    Tensor changed(a.out.data(), {2, rows, width}, bf16, device, {yb, yp, dense ? 0 : 1});
    require(!plan.run_if_supported(ctx, {a.input, changed}, {}), "changed strides accepted");
    plan.run(ctx, a);
    check(cnrtQueueSync(queues[k].value));
    require(inputs[k].get<Word>() == input, "rebound input modified");
    require(outputs[k].get<Word>() == expected, "rebound result or guard mismatch");
  }
}
} // namespace

int main() {
  cambricon_test::use_isolated_card();
  constexpr int count = 32 * 24580;
  const auto reference = run(count / 32, 32, 1, 1, 0);
  require(run(32, 24580, 1, 1, 0) == reference, "dense mismatch");
  require(run(64, 12290, 1, 1, 7) == reference, "padded mismatch");
  require(run(32, 24580, 2, 3, 5) == reference, "strided mismatch");
  const auto wide = run(2 * 128 * 4304 / 32, 32, 1, 1, 0);
  require(run(256, 4304, 1, 1, 17) == wide, "padded group mismatch");
  rebind(wide, true);
  rebind(wide, false);
  std::cout << "packed BF16 SiLU and multiply passed\n";
}
