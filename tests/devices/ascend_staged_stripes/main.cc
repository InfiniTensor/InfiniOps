#include <infini/ops/contracts/silu_and_mul_staged.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <iostream>
#include <tuple>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Op = contracts::SiluAndMulStaged;
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
const Policy stripes{"ascend_vector.ascend.activation.silu_and_mul_staged.stripes"};
const Policy original{"ascend.ascendc.silu_and_mul_staged.v2"};

Words pairs(std::size_t rows, std::size_t width, unsigned seed) {
  Words x(3 * rows * width + 64, 0x55aa);
  for (std::size_t i = 0; i < rows * width; ++i) {
    auto p = 16 + i + i / width * width;
    x[p] = Word(i + seed);
    x[p + width] = Word((i + seed) * 40503u + 1);
    // Include an explicit witness of the intermediate BF16 rounding.
    if (i == 0) {
      x[p] = 0x3f00;
      x[p + width] = 0x3fc0;
    }
  }
  return x;
}

void exercise(const Context &ctx, const Context &other, std::size_t m, std::size_t w) {
  const auto n = m * w;
  const auto &r = sdk::global_registry();
  auto input = pairs(m, w, 0), changed = pairs(m, w, 12345);
  Words blank(n + 32, 0xa55a);
  Buffer<Word> x(ctx.stream, input), u(ctx.stream, changed);
  Buffer<Word> y(ctx.stream, blank), v(ctx.stream, blank);
  auto ptr = [&](const Buffer<Word> &buf) {
    return static_cast<Word *>(buf.view(ctx.device, {1}, bf).data()) + 16;
  };
  auto args = [&](Word *p, Word *q) {
    return Op::Args{Tensor(p, {m, 2 * w}, bf, ctx.device), Tensor(q, {m, w}, bf, ctx.device)};
  };
  auto *p = ptr(x), *q = ptr(y);
  auto a = args(p, q), b = args(ptr(u), ptr(v));
  require(bool(r.can_prepare<Op>(ctx, a, {}, stripes)), "stripes missing");
  require(r.can_replace<Op>(ctx, a, {}, stripes) ==
              bool(r.can_prepare<Op>(ctx, a, {}, original)), "replacement domain");
  auto plan = r.prepare<Op>(ctx, a, {}, stripes);
  require(plan.provider_id() == stripes.provider_id && !plan.workspace_size_in_bytes() &&
              !plan.capture_safe(), "stripes plan");
  for (auto *alias : {p - 16, p, p + n, p + 2 * n - 16})
    require(!plan.run_if_supported(ctx, args(p, alias), {}), "overlap");
  require(!plan.run_if_supported(ctx, args(p + 1, q), {}), "input alignment");
  require(!plan.run_if_supported(ctx, args(p, q + 1), {}), "output alignment");
  require(!plan.run_if_supported(other, a, {}), "stream mismatch");
  check(rt::StreamSynchronize(other.stream), "stream mismatch sync");
  x.compare(input);
  y.compare(blank);

  // The default on older toolkits needs width % 256 == 0. Repack the
  // same pairs to compare exceptional values under the same device math.
  auto reference = [&](unsigned seed) {
    auto packed = pairs(n / 256, 256, seed);
    Buffer<Word> rx(ctx.stream, packed), ry(ctx.stream, blank);
    Op::Args ref{Tensor(ptr(rx), {n / 256, 512}, bf, ctx.device),
                 Tensor(ptr(ry), {n / 256, 256}, bf, ctx.device)};
    r.prepare_fixed<Op>(ctx, ref, {}, original).run(ctx, ref);
    auto out = ry.read();
    require(out.at(16) == 0x3eee, "lost staged rounding");
    rx.compare(packed);
    return out;
  };
  auto first = reference(0), second = reference(12345);
  plan.run(ctx, a);
  y.compare(first);
  plan.run(ctx, b);
  v.compare(second);
  y.compare(first);
  plan.run(ctx, args(ptr(u), q));
  y.compare(second);
  plan.run(ctx, args(p, ptr(v)));
  v.compare(first);

  if (m == 23 && w == 17408) {
    // Four public calls admit this key. Each subsequent request submits
    // exactly once. Nine dispatches include both contenders, not a win.
    require(!r.invoke_online<Op>(ctx, a, {}, stripes), "pinned policy intercepted");
    for (int i = 0; i < 4; ++i) {
      functional::silu_and_mul_staged_args(ctx, a);
      y.compare(first);
    }
    std::string trace;
    for (int i = 0; i < 20; ++i) {
      auto live = args(i % 2 ? p : ptr(u), q);
      bool dispatched = r.invoke_online<Op>(ctx, live, {}, {});
      if (!dispatched)
        r.prepare_for<Op>(ctx, live, {}, sdk::Use::Immediate).call(ctx, live);
      trace += dispatched ? '1' : '0';
      y.compare(i % 2 ? first : second);
    }
    auto flag = std::getenv("INFINIOPS_ONLINE");
    const bool disabled = flag && std::string(flag) == "0";
    require(disabled ? trace == std::string(20, '0')
                     : trace == "11111111100000000000" || trace == std::string(20, '1'),
            "unexpected online trace");
    std::cout << "online dispatch " << trace << std::endl;
  }
  if (w % 256 == 0) {
    require(r.prepare<Op>(ctx, a, {}).provider_id() == original.provider_id, "retained default");
    for (auto &policy : {Policy{}, stripes}) {
      unsigned prepared = 0;
      auto cached = [&](const Op::Args &live) {
        auto key = std::make_tuple(reinterpret_cast<std::uintptr_t>(ctx.stream), policy.provider_id);
        sdk::cached_call<Op>(r, ctx, live, key, [&] {
          ++prepared;
          auto cached_plan = r.prepare_for<Op>(ctx, live, {}, sdk::Use::Cached, policy);
          require(cached_plan.provider_id() == (policy.provider_id.empty() ? original : stripes).provider_id,
                  "cached provider");
          return cached_plan;
        });
      };
      cached(a);
      y.compare(first);
      cached(b);
      v.compare(second);
      require(prepared == 1, "cache did not reuse plan");
    }
    r.clear_plan_cache();
  }
  r.prepare<Op>(other, a, {}, stripes).run(other, a);
  check(rt::StreamSynchronize(other.stream), "second stream");
  y.compare(first);
  x.compare(input);
  u.compare(changed);
  std::cout << "PASS stripes " << m << "x" << w << std::endl;
}

void reject(const Context &ctx) {
  const auto &r = sdk::global_registry();
  Buffer<Word> x(ctx.stream, Words(4096, 0x3f00)), y(ctx.stream, Words(2048, 0x55aa));
  auto miss = [&](std::size_t m, std::size_t w, DataType dtype) {
    Op::Args a{x.view(ctx.device, {m, 2 * w}, dtype), y.view(ctx.device, {m, w}, dtype)};
    require(!r.can_prepare<Op>(ctx, a, {}, stripes), "accepted unsupported shape or dtype");
    require(!r.can_replace<Op>(ctx, a, {}, stripes), "unsafe replacement");
    for (int i = 0; i < 8; ++i)
      require(!r.invoke_online<Op>(ctx, a, {}, {}), "executed unsupported candidate");
  };
  // The unpadded shared suite cases are outside the DMA domain.
  miss(1, 1, bf);
  miss(1, 2, DataType::kFloat16);
  miss(2, 2, DataType::kFloat32);
  miss(0, 512, bf);
  miss(32, 0, bf);
  miss(1, 256, bf);
  miss(64, 24, bf);
  miss(1, 512, DataType::kFloat16);
  miss(1, 512, DataType::kFloat32);
  Op::Args padded{Tensor(x.view(ctx.device, {1}, bf).data(), {2, 512}, bf, ctx.device, {528, 1}),
                  y.view(ctx.device, {2, 256}, bf)};
  require(!r.can_prepare<Op>(ctx, padded, {}, stripes), "non-contiguous input");
  Op::Args huge{Tensor(nullptr, {1, 4294967296ULL}, bf, ctx.device),
                Tensor(nullptr, {1, 2147483648ULL}, bf, ctx.device)};
  require(!r.can_prepare<Op>(ctx, huge, {}, stripes), "packed offset overflow");
  x.compare(Words(4096, 0x3f00));
  y.compare(Words(2048, 0x55aa));
  Words input(512);
  input[0] = input[255] = 0x3f00;
  input[256] = input[511] = 0x4040;
  Buffer<Word> aligned(ctx.stream, input);
  Op::Args tail{aligned.view(ctx.device, {1, 512}, bf), y.view(ctx.device, {1, 256}, bf)};
  functional::silu_and_mul_staged_args(ctx, tail);
  Words expected(2048, 0x55aa);
  std::fill_n(expected.begin(), 256, 0);
  expected[0] = expected[255] = 0x3f6e;
  aligned.compare(input);
  y.compare(expected);
}
} // namespace

int main() {
  try {
    auto device = select_device(0);
    Stream first, second;
    Context a(device), b(device);
    a.stream = first.value;
    b.stream = second.value;
    reject(a);
    exercise(a, b, 32, 16);
    exercise(a, b, 32, 48);
    exercise(a, b, 1, 512);
    for (auto w : {7152, 7168, 7184}) exercise(a, b, 64, w);
    for (auto w : {3072, 9728, 12288, 17408})
      for (auto m : {1, 11, 23, 33}) exercise(a, b, m, w);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
