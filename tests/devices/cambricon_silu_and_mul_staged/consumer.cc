// Installed next SDK with cambricon/cnnl/silu_and_mul_staged_v2.
#include "../cambricon_common/device.h"
#include <infini/ops/contracts/silu_and_mul_staged.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::SiluAndMulStaged;
static_assert(Op::version == 2);
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr Word guard = 0x52a5;
const Device device(Device::Type::kCambricon, 0);

Word *ptr(Buffer &buffer) { return static_cast<Word *>(buffer.data); }

Op::Args views(Word *input, Word *output, std::size_t rows, std::size_t width) {
  return {Tensor(input, {rows, 2 * width}, bf, device),
          Tensor(output, {rows, width}, bf, device)};
}

Words packed(std::size_t rows, std::size_t width, int offset, unsigned seed) {
  Words x(2 * rows * width + 128, guard);
  for (std::size_t i = 0; i < rows * width; ++i) {
    const auto j = offset + i + i / width * width;
    Word gate = Word(i + seed);
    x[j] = gate;
    x[j + width] = Word(gate * 40503u + 1);
  }
  return x;
}

void bind(Context &ctx, Buffer &ws) {
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
}

// Keep the provider's exact FP32 exponential and NaN behavior. Both halves
// enumerate all 65536 BF16 encodings. Row boundaries move in the test below.
Words reference(Context ctx) {
  auto x = packed(256, 256, 0, 0);
  Buffer a(2 * x.size()), b(2 * 65536);
  a.put(x);
  auto args = views(ptr(a), ptr(b), 256, 256);
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {});
  Buffer ws(plan.workspace_size_in_bytes());
  bind(ctx, ws);
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(a.get<Word>() == x, "reference modified input");
  return b.get<Word>();
}

template <class F> void rejected(F run) {
  try {
    run();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid binding accepted");
}

void exercise(Context ctx, Context other, const Words &ref, std::size_t rows, std::size_t width) {
  const auto n = rows * width;
  auto x = packed(rows, width, 64, 0);
  Words blank(n + 128, guard);
  Buffer a(2 * x.size()), b(2 * blank.size());
  a.put(x);
  b.put(blank);
  Word *p = ptr(a) + 64, *q = ptr(b) + 64;
  auto args = views(p, q, rows, width);
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Op>(ctx, args, {});
  require(plan.provider_id() == "cambricon.cnnl.silu_and_mul_staged.v2", "wrong provider");
  Buffer ws(plan.workspace_size_in_bytes());
  bind(ctx, ws);
  bind(other, ws);
  if (n) {
    for (auto delta : {std::size_t(0), width, 2 * n - 1})
      require(!plan.run_if_supported(ctx, views(p, p + delta, rows, width), {}), "alias");
    require(!plan.run_if_supported(ctx, views(p, q, rows, width - 1), {}), "changed width");
    rejected([&] { plan.run(other, args); });
    if (ws.bytes) {
      Context bad = ctx;
      --bad.workspace_size_in_bytes;
      require(!plan.run_if_supported(bad, args, {}), "short workspace");
      bad = ctx;
      bad.workspace = static_cast<char *>(ws.data) + 1;
      rejected([&] { plan.run(bad, args); });
      bad.workspace = a.data;
      rejected([&] { plan.run(bad, args); });
      bad.workspace = b.data;
      rejected([&] { plan.run(bad, args); });
    }
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(other.stream)));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(a.get<Word>() == x && b.get<Word>() == blank, "invalid call wrote data");
  }
  auto verify = [&](Buffer &out, int offset, unsigned seed) {
    Words expected = blank;
    for (std::size_t i = 0; i < n; ++i)
      expected[offset + i] = ref[Word(i + seed)];
    require(out.get<Word>() == expected, "output or padding mismatch");
  };
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  verify(b, 64, 0);
  auto changed = packed(rows, width, 1, 29317);
  Buffer c(a.bytes), d(b.bytes);
  c.put(changed);
  d.put(blank);
  auto rebound = views(ptr(c) + 1, ptr(d) + 1, rows, width);
  plan.run(ctx, rebound);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  verify(d, 1, 29317);
  verify(b, 64, 0);
  require(a.get<Word>() == x && c.get<Word>() == changed, "input changed");

  // A fresh plan owns the second queue. BF16(SiLU(1)) * 1.109375
  // rounds to 0x3f4f, while a single final rounding gives 0x3f50.
  for (std::size_t i = 0; i < n; ++i) {
    auto j = 1 + i + i / width * width;
    changed[j] = 0x3f80;
    changed[j + width] = 0x3f8e;
  }
  c.put(changed);
  d.put(blank);
  auto second = reg.prepare<Op>(other, rebound, {});
  Buffer scratch(second.workspace_size_in_bytes());
  bind(other, scratch);
  second.run(other, rebound);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(other.stream)));
  std::fill_n(blank.begin() + 1, n, 0x3f4f);
  require(c.get<Word>() == changed && d.get<Word>() == blank, "staged rounding");
  std::cout << "PASS " << rows << "x" << width << " " << plan.provider_id() << std::endl;
}
} // namespace

int main() {
  use_isolated_card();
  Queue first, second;
  Context a(device), b(device);
  a.stream = first.value;
  b.stream = second.value;
  auto ref = reference(a);
  exercise(a, b, ref, 0, 12288);
  exercise(a, b, ref, 3, 0);
  for (auto width : {63, 64, 65, 4303, 4304, 4305, 6144, 12287, 12288, 12289})
    exercise(a, b, ref, 23, width);
  exercise(a, b, ref, 330, 12288);
  exercise(a, b, ref, 403, 12288);
  exercise(a, b, ref, 4096, 4304);
}
