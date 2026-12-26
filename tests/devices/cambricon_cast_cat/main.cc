#include "device.h"
#include <infini/ops/contracts/cast_cat.h>

#include <iostream>
#include <numeric>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::CastCat;
using BF = std::uint16_t;
using FP = std::uint32_t;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;

FP reference(BF bits) {
  return (bits & 0x7fffu) > 0x7f80u ? 0x7f800001u : FP(bits) << 16;
}

void run(Context &ctx, Queue &other, std::size_t rows, std::vector<std::size_t> widths) {
  const auto pitch = std::accumulate(widths.begin(), widths.end(), std::size_t{0});
  const auto nx = rows * pitch + widths.size() * 7 + 8;
  const auto ny = rows * pitch + 8;
  Buffer a(nx * sizeof(BF)), b(a.bytes), c(ny * sizeof(FP)), d(c.bytes);
  std::vector<BF> x(nx, 0xacac), y(x);
  std::vector<FP> poison(ny, 0x71a527e3), first(poison), second(poison);
  auto bind = [&](Buffer &src, Buffer &dst, std::size_t shift, auto &raw, auto &gold) {
    Op::Args args{{}, Tensor(static_cast<FP *>(dst.data) + shift, {rows, pitch}, fp, ctx.device)};
    std::size_t start = shift, col = 0;
    for (auto w : widths) {
      args.inputs.emplace_back(static_cast<BF *>(src.data) + start, Tensor::Shape{rows, w}, bf, ctx.device);
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t k = 0; k < w; ++k) {
          // The longest rows cover every BF16 word, including signaling NaNs.
          const BF bits = BF(49157u * k + 7919u * r + col + shift);
          raw[start + r * w + k] = bits;
          gold[shift + r * pitch + col + k] = reference(bits);
        }
      start += rows * w + 7;
      col += w;
    }
    src.put(raw);
    dst.put(poison);
    return args;
  };
  auto one = bind(a, c, 1, x, first);
  auto two = bind(b, d, 3, y, second);
  auto original = ctx.stream;
  const auto &reg = sdk::global_registry();
  {
    auto plan = reg.prepare_for<Op>(ctx, one, {-1}, sdk::Use::Retained);
    require(plan.provider_id() == std::string("cambricon_bang.cambricon.movement.cast_cat.rows"),
            "unexpected CastCat provider");
    require(!plan.workspace_size_in_bytes(), "unexpected scratch");
    plan.run(ctx, one);
    // A retained plan must finish its previous submissions before changing queues.
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(original)));
    ctx.stream = other.value;
    plan.run(ctx, two);
    check(cnrtQueueSync(other.value));
    ctx.stream = original;
  }
  require(c.get<FP>() == first && d.get<FP>() == second, "CastCat payload or guard");
  require(a.get<BF>() == x && b.get<BF>() == y, "CastCat input mutation");
}

void reject_late_alias(Context &ctx) {
  // A bad final binding must be rejected before the first full batch writes.
  const auto &reg = sdk::global_registry();
  constexpr std::size_t count = 61;
  Buffer src(2 * sizeof(BF)), dst(2 * count * sizeof(FP));
  std::vector<BF> words{0x3f80, 0x4000};
  std::vector<FP> poison(2 * count, 0x71a527e3);
  src.put(words);
  dst.put(poison);
  Tensor x(src.data, {2, 1}, bf, ctx.device);
  Op::Args args{std::vector<Tensor>(count, x), Tensor(dst.data, {2, count}, fp, ctx.device)};
  auto plan = reg.prepare_for<Op>(ctx, args, {1}, sdk::Use::Cached);
  args.inputs.pop_back();
  args.inputs.emplace_back(static_cast<BF *>(dst.data) + 1, Tensor::Shape{2, 1}, bf, ctx.device);
  require(!reg.can_prepare<Op>(ctx, args, {1}), "late alias prepared");
  require(!plan.run_if_supported(ctx, args, {1}), "late alias submitted");
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(dst.get<FP>() == poison && src.get<BF>() == words, "partial write before rejection");
}

void bindings(Context &ctx) {
  const auto &reg = sdk::global_registry();
  Buffer a(64), b(64);
  std::vector<BF> src(32);
  std::iota(src.begin(), src.end(), 0x7f7f);
  a.put(src);
  auto x = Tensor(a.data, {2, 2}, bf, ctx.device);
  auto y = Tensor(b.data, {2, 4}, fp, ctx.device);
  Op::Args args{{x, x}, y};
  require(!reg.can_prepare<Op>(ctx, args, {2}), "bad axis");
  require(!reg.can_prepare<Op>(ctx, args, {0}), "bad concatenation");
  require(!reg.can_prepare<Op>(ctx, {{}, y}, {1}), "empty list");
  auto direct = reg.prepare_for<Op>(ctx, args, {1}, sdk::Use::Immediate);
  direct.run(ctx, args);
  auto plan = reg.prepare_for<Op>(ctx, args, {1}, sdk::Use::Cached);
  auto reject = [&](const Op::Args &bad) {
    try {
      plan.run(ctx, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("accepted bad binding");
  };
  auto invalid = [&](const Tensor &late) {
    Op::Args bad{{x, late}, y};
    require(!reg.can_prepare<Op>(ctx, bad, {1}), "illegal or unsupported input");
    reject(bad);
  };
  invalid(Tensor(static_cast<BF *>(b.data) + 1, {2, 2}, bf, ctx.device));
  invalid(Tensor(a.data, {2, 2}, fp, ctx.device));
  invalid(Tensor(a.data, {2, 2}, bf, ctx.device, {3, 1}));
  invalid(Tensor(static_cast<char *>(a.data) + 1, {2, 2}, bf, ctx.device));
  reject({{x, Tensor(nullptr, {2, 2}, bf, ctx.device)}, y});
  reject({{Tensor(a.data, {2, 4}, bf, ctx.device)}, y});
  reject({{Tensor(a.data, {2, 1}, bf, ctx.device), Tensor(a.data, {2, 3}, bf, ctx.device)}, y});
  reject({{x, x}, Tensor(b.data, {2, 4}, fp, ctx.device, {1, 1})});
  auto blank = ctx;
  blank.stream = nullptr;
  require(!reg.can_prepare<Op>(blank, args, {1}), "null stream");
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto out = b.get<FP>();
  for (int i = 0; i < 8; ++i)
    require(out[i] == reference(src[i / 4 * 2 + i % 2]), "repeated input");
}
} // namespace

int main() {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  bindings(ctx);
  reject_late_alias(ctx);
  for (auto count : {1, 59, 60, 61, 120, 121, 441}) {
    std::vector<std::size_t> widths(count, 33);
    widths.insert(widths.begin() + 1, 0);
    widths.push_back(0);
    run(ctx, second, 8, widths);
  }
  for (auto rows : {1, 3, 8, 13})
    run(ctx, second, rows, {1, 63, 64, 65, 32767, 32768, 32769, 65539, 131071});
  run(ctx, second, 8, {0, 0});
  run(ctx, second, 0, {8, 9});
  std::cout << "CAST_CAT_PASS all BF16 words, guards, rebind, streams, tails, repeated reads, rejects\n";
  return 0;
}
