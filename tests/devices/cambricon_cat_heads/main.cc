// Standalone test for an mtp_592 SDK built with INFINIOPS_CAMBRICON_CAT_HEADS.
#include "device.h"
#include <infini/ops/contracts/cat.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Cat = contracts::Cat;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;

void verify(Context ctx, Queue& first, Queue& second, std::size_t heads, std::size_t tokens,
            int axis, bool shared = false) {
  const auto half = heads * tokens * 128;
  const auto size = 2 * half + 256;
  Buffer left(size * 2), right(size * 2), out(size * 2);
  auto bind = [&](std::size_t i, std::size_t j, std::size_t k) {
    const Tensor::Shape shape{1, heads, tokens, 128};
    auto* a = static_cast<Word*>(left.data) + i;
    auto* b = static_cast<Word*>(shared ? left.data : right.data) + j;
    auto* y = static_cast<Word*>(out.data) + k;
    return Cat::Args{{Tensor(a, shape, bf16, ctx.device),
                      Tensor(b, shape, bf16, ctx.device,
                             {0, 256, Tensor::Stride(heads * 256), 1})},
                     Tensor(y, {1, heads, tokens, 256}, bf16, ctx.device)};
  };
  ctx.stream = first.value;
  const auto& registry = sdk::global_registry();
  auto args = bind(0, 0, 0);
  auto plan = registry.prepare<Cat>(ctx, args, {axis});
  require(plan.provider_id() == std::string("cambricon.bang.cat:") + Cat::hash, "provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  auto reject = [&](const Cat::Args& bad) {
    try {
      plan.run(ctx, bad);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid Cat rebind accepted");
  };
  const auto& a0 = args.inputs[0];
  const auto& b0 = args.inputs[1];
  const Tensor alias(out.data, b0.shape(), bf16, ctx.device, b0.strides());
  const Cat::Args bad{{a0, alias}, args.out};
  require(!registry.can_prepare<Cat>(ctx, bad, {axis}), "accepted overlap");
  reject(bad);
  const Tensor unaligned(static_cast<char*>(left.data) + 1, a0.shape(), bf16, ctx.device);
  reject({{unaligned, b0}, args.out});
  reject({{b0, a0}, args.out});

  auto run = [&](Queue& queue, std::size_t i, std::size_t j, std::size_t k, unsigned seed) {
    std::vector<Word> a(size), b(size), expected(size, 0xcdef);
    // Odd factors enumerate all 65536 bit patterns including NaN payloads,
    // infinities, signed zeros and subnormals. Check source gaps and guards too.
    for (std::size_t n = 0; n < size; ++n) {
      a[n] = Word(n * 1337 + seed);
      b[n] = Word(n * 517 + 7 * seed + n / 65536);
    }
    left.put(a);
    right.put(b);
    out.put(expected);
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t t = 0; t < tokens; ++t) {
        const auto row = h * tokens + t;
        auto* dst = expected.data() + k + row * 256;
        std::copy_n(a.data() + i + row * 128, 128, dst);
        std::copy_n((shared ? a : b).data() + j + (t * heads + h) * 256, 128, dst + 128);
      }
    }
    ctx.stream = queue.value;
    plan.run(ctx, bind(i, j, k));
    check(cnrtQueueSync(queue.value));
    require(out.get<Word>() == expected, "output or guard");
    require(left.get<Word>() == a && right.get<Word>() == b, "input changed");
  };
  run(first, 0, 0, 0, 143);
  run(second, 1, 3, 5, 144);
  run(first, 63, 65, 127, 145);
}
}  // namespace

int main() {
  using namespace infini::ops;
  using namespace cambricon_test;
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  for (auto h : {4, 8}) {
    for (auto t : {256, 257, 316, 329, 407, 511, 512, 513, 519, 1023, 1024})
      verify(ctx, first, second, h, t, t % 2 ? -1 : 3);
    verify(ctx, first, second, h, 329, -1, true);
  }
  std::cout << "CAT_HEADS_PASS 24 plans 72 runs guards rebind streams aliases BF16\n";
}
