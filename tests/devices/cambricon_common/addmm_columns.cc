// Standalone next Addmm regression. Keep the vision projection widths while
// shrinking M and K to exercise the bounded, ordered BANG implementation.
#include "device.h"
#include <infini/ops/contracts/addmm.h>

#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::Addmm;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0xdead, nan_word = 0x7fc0;

// Every test integer is exactly representable in BF16.
Word whole(int value) {
  float x = static_cast<float>(value);
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return static_cast<Word>(bits >> 16);
}

void exercise(Device device, std::size_t n, std::size_t k, bool pitched, Op::Attrs attrs) {
  constexpr std::size_t m = 5;
  const long pitch = static_cast<long>(n) + (pitched ? 7 : 0);
  const long step = pitched ? 2 : 1;
  const long depth = static_cast<long>(k) + (pitched ? 3 : 0);
  Buffer x((m * depth + 3) * sizeof(Word)), w((n * depth + 3) * sizeof(Word)),
      b((n * step + 3) * sizeof(Word)), y((m * pitch + 3) * sizeof(Word));
  auto args = [&](int offset) -> Op::Args {
    return {Tensor(static_cast<Word *>(b.data) + offset, {n}, bf16, device, {step}),
            Tensor(static_cast<Word *>(x.data) + offset, {m, k}, bf16, device, {depth, 1}),
            Tensor(static_cast<Word *>(w.data) + offset, {k, n}, bf16, device, {1, depth}),
            Tensor(static_cast<Word *>(y.data) + offset, {m, n}, bf16, device, {pitch, 1})};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const Policy policy{"cambricon_bang.cambricon.linear_algebra.addmm.strided"};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args(0), attrs, policy);
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  for (int offset : {0, 1}) {
    ctx.stream = offset ? second.value : first.value;
    const auto live = args(offset);
    auto *out = static_cast<Word *>(y.data) + offset;
    for (const auto *input : {&live.bias, &live.input, &live.other}) {
      if (!input->numel()) continue;
      Tensor alias(const_cast<void *>(input->data()), {m, n}, bf16, device, {pitch, 1});
      require(!plan.run_if_supported(ctx, {live.bias, live.input, live.other, alias}, attrs),
              "accepted an output overlapping an input");
    }
    Tensor overlap(out + 1, {m, n}, bf16, device, {pitch, 1});
    Tensor shifted(out, {n}, bf16, device, {step});
    require(!plan.run_if_supported(ctx, {shifted, live.input, live.other, overlap}, attrs),
            "accepted partial overlap");
    Tensor changed(out, {m, n}, bf16, device, {pitch + 1, 1});
    require(!plan.run_if_supported(ctx, {live.bias, live.input, live.other, changed}, attrs),
            "accepted changed output pitch");
    auto invalid = attrs;
    invalid.beta = std::numeric_limits<float>::infinity();
    require(!sdk::global_registry().can_prepare<Op>(ctx, live, invalid, policy), "accepted infinite beta");

    std::vector<Word> a(x.bytes / 2, guard), weights(w.bytes / 2, guard);
    std::vector<Word> bias(b.bytes / 2, guard), expected(y.bytes / 2, guard);
    y.put(expected);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < k; ++j)
        a[offset + i * depth + j] = attrs.alpha ? whole(j + 1 == k ? int(i) - 2 : 0) : nan_word;
    }
    for (std::size_t col = 0; col < n; ++col) {
      const int u = int((col + offset) % 17) - 8;
      const int v = int((col * 3 + offset) % 13) - 6;
      bias[offset + col * step] = attrs.beta ? whole(v) : nan_word;
      for (std::size_t j = 0; j < k; ++j)
        weights[offset + col * depth + j] = attrs.alpha ? whole(j + 1 == k ? u : 1) : nan_word;
      for (std::size_t i = 0; i < m; ++i) {
        const int product = k ? (int(i) - 2) * u : 0;
        expected[offset + i * pitch + col] = whole(int(attrs.alpha) * product + int(attrs.beta) * v);
      }
    }
    x.put(a);
    w.put(weights);
    b.put(bias);
    plan.run(ctx, live);
    check(cnrtQueueSync(offset ? second.value : first.value));
    require(y.get<Word>() == expected, "wrong Addmm column, padding, guard or signed zero");
    require(x.get<Word>() == a && w.get<Word>() == weights && b.get<Word>() == bias,
            "Addmm changed an input");
  }
  std::cout << plan.provider_id() << " N=" << n << " K=" << k << " pitch=" << pitch
            << " alpha=" << attrs.alpha << " beta=" << attrs.beta << " passed\n";
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  for (auto n : {1024, 1152, 4304, 4608, 17216}) {
    exercise(device, n, 17, false, {});
    exercise(device, n, 17, true, {-2.f, 3.f, false});
  }
  exercise(device, 1151, 17, true, {0.f, 1.f, false});
  exercise(device, 1153, 17, true, {1.f, 0.f, false});
  exercise(device, 4304, 17, true, {-0.f, -0.f, false});
  exercise(device, 4304, 0, true, {});
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
