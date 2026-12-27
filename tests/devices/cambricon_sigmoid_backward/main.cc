#include "device.h"
#include <infini/ops/contracts/sigmoid_backward.h>
#include <cstring>
#include <iostream>
#include <utility>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::SigmoidBackward;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;

float widen(Word value) {
  const std::uint32_t bits = std::uint32_t(value) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

Word reference(Word grad, Word saved) {
  const float x = widen(saved);
  const float product = widen(grad) * (1.f - x);
  const float value = product * x;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void check_case(Context ctx, Queue &other, std::size_t count, int fixed = -1) {
  const auto size = count + 160;
  Buffer x(size * sizeof(Word)), g(x.bytes), y(x.bytes);
  const auto shape = count && count % 4096 == 0
      ? Tensor::Shape{1, count / 4096, 4096} : Tensor::Shape{count};
  auto bind = [&](std::size_t shift) {
    auto view = [&](Buffer &buf, std::size_t offset) {
      return Tensor(static_cast<Word *>(buf.data) + 64 + offset, shape, bf, ctx.device);
    };
    return Op::Args{view(g, 3 * shift), view(x, shift), view(y, 5 * shift)};
  };
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare_for<Op>(ctx, bind(0), {}, sdk::Use::Retained);
  require(plan.workspace_size_in_bytes() == 0, "unexpected scratch");
  for (int shift : {0, 1}) {
    if (shift) ctx.stream = other.value;
    std::vector<Word> saved(size, 0xdead), grad(size, 0xbeef), poison(size, 0x5555), gold(poison);
    for (std::size_t i = 0; i < count; ++i) {
      // Sweep all BF16 words in both operand positions, including signed NaNs.
      Word a = Word(i), b = fixed < 0 ? Word(i * 73 + 11 + (i >> 16)) : Word(fixed);
      if (shift) std::swap(a, b);
      saved[64 + shift + i] = a;
      grad[64 + 3 * shift + i] = b;
      gold[64 + 5 * shift + i] = reference(b, a);
    }
    x.put(saved);
    g.put(grad);
    y.put(poison);
    auto args = bind(shift);
    plan.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(y.get<Word>() == gold, "BF16 sigmoid gradient or guard mismatch");
    require(x.get<Word>() == saved && g.get<Word>() == grad, "input mutation");
  }
}

void bindings(Context &ctx) {
  const auto &reg = sdk::global_registry();
  Buffer a(1024), b(1024), c(1024);
  Tensor x(a.data, {8, 32}, bf, ctx.device), g(b.data, {8, 32}, bf, ctx.device);
  Tensor y(c.data, {8, 32}, bf, ctx.device);
  auto plan = reg.prepare_for<Op>(ctx, {g, x, y}, {}, sdk::Use::Cached);
  auto reject = [&](const Op::Args &bad) {
    require(!reg.can_prepare<Op>(ctx, bad, {}), "illegal binding accepted");
    require(!plan.run_if_supported(ctx, bad, {}), "illegal rebinding submitted");
  };
  reject({g, x, x});
  reject({g, x, g});
  reject({g, x, Tensor(static_cast<Word *>(a.data) + 1, {8, 32}, bf, ctx.device)});
  reject({g, x, Tensor(static_cast<char *>(c.data) + 1, {8, 32}, bf, ctx.device)});
  reject({g, Tensor(a.data, {256}, bf, ctx.device), y});
  reject({g, Tensor(a.data, {8, 32}, bf, ctx.device, {33, 1}), y});
  reject({g, Tensor(a.data, {8, 32}, DataType::kFloat32, ctx.device), y});
  require(!plan.run_if_supported(ctx, {Tensor(nullptr, {8, 32}, bf, ctx.device), x, y}, {}),
          "null gradient submitted");

  std::vector<float> saved(256, 0.25f), grad(256, -2.f);
  a.put(saved);
  b.put(grad);
  auto fp = [&](Buffer &buf) { return Tensor(buf.data, {8, 32}, DataType::kFloat32, ctx.device); };
  Op::Args args{fp(b), fp(a), fp(c)};
  auto direct = reg.prepare_for<Op>(ctx, args, {}, sdk::Use::Immediate);
  direct.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(c.get<float>() == std::vector<float>(256, -0.375f), "FP32 fallback");
}
} // namespace

int main() {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, other;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  bindings(ctx);
  for (int word : {0, 0x8000, 1, 0x807f, 0x80, 0x3f00, 0x3f80, 0xbf80,
                   0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81, 0xffc1, -1})
    check_case(ctx, other, 65536, word);
  for (auto count : {0, 1, 63, 64, 255, 256, 257, 4095, 4096, 4097, 8191,
                     8192, 8193, 393215, 393216, 393217, 577 * 4096, 577 * 4096 + 1})
    check_case(ctx, other, count);
  std::cout << "PASS sigmoid backward, BF16 words, tails, gradients, guards, rebind, queues, FP32\n";
}
