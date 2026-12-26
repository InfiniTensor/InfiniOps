#include "device.h"
#include <infini/ops/contracts/masked_fill_scalar.h>

#include <algorithm>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::MaskedFillScalar;
using Word = std::uint16_t;
using Byte = unsigned char;

void exercise(Context ctx, std::size_t rows, bool expanded, double value) {
  constexpr std::size_t width = 4096;
  const auto &registry = sdk::global_registry();
  const auto count = rows * (width + 1) + 16;
  std::vector<Word> input(count), clean(count, 0xdead);
  // Sweep every BF16 encoding including both NaN signs and payloads.
  for (std::size_t i = 0; i < count; ++i) input[i] = static_cast<Word>(i * 47);
  std::vector<Byte> flags(rows + 16, 0xff);
  Buffer x(count * sizeof(Word)), y(x.bytes), m(flags.size());
  auto view = [&](Buffer &b, int offset) {
    return Tensor(static_cast<Word *>(b.data) + offset, {1, rows, width},
                  DataType::kBFloat16, ctx.device);
  };
  auto mask = [&](Buffer &b, int offset) {
    return Tensor(static_cast<Byte *>(b.data) + offset, {1, rows, expanded ? width : 1},
                  DataType::kBool, ctx.device, {static_cast<std::ptrdiff_t>(rows), 1, expanded ? 0 : 1});
  };
  Op::Args args{view(x, 0), mask(m, 0), view(y, 0)};
  // A dense plan may never rebind to a pitched view.
  Tensor padded(y.data, {1, rows, width}, DataType::kBFloat16, ctx.device,
                {static_cast<std::ptrdiff_t>(rows * (width + 1)), width + 1, 1});
  const Op::Args binding{args.input, args.mask, expanded ? args.input : args.out};
  auto plan = registry.prepare<Op>(ctx, binding, {value});
  require(plan.provider_id() == "cambricon.cnnl.masked_fill_scalar:" + std::string(Op::hash) &&
          !plan.workspace_size_in_bytes(), "expected direct BF16 row path");
  require(!plan.run_if_supported(ctx, {args.input, args.mask, padded}, {value}),
          "dense plan accepted pitched output");
  const Op::Args overlap{args.input, args.mask, view(x, 1)};
  const Op::Args mask_alias{args.input, mask(y, 0), args.out};
  for (const auto &bad : {overlap, mask_alias})
    require(!registry.can_prepare<Op>(ctx, bad, {value}) &&
            !plan.run_if_supported(ctx, bad, {value}), "accepted unsafe alias");
  require(!plan.run_if_supported(ctx, args, {-0.0}), "accepted a changed scalar");

  Queue second;
  const auto first = ctx.stream;
  for (int k = 0; k < 4; ++k) {
    const bool alias = k & 1;
    const int src = k + 1, dst = alias ? src : 7 - k;
    for (std::size_t row = 0; row < rows; ++row)
      flags[k + row] = k == 0 ? 0 : k == 1 ? 1 : row % 17 == 3 ? 0x80 : 0;
    x.put(input);
    y.put(clean);
    m.put(flags);
    ctx.stream = k & 1 ? first : second.value;
    plan.run(ctx, {view(x, src), mask(m, k), view(alias ? x : y, dst)});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto expected = alias ? input : clean;
    for (std::size_t row = 0; row < rows; ++row) {
      auto out = expected.begin() + dst + row * width;
      if (flags[k + row])
        std::fill_n(out, width, value == 0 ? 0 : 0xff80);
      else
        std::copy_n(input.begin() + src + row * width, width, out);
    }
    require(x.get<Word>() == (alias ? expected : input) &&
            y.get<Word>() == (alias ? clean : expected) &&
            m.get<Byte>() == flags, "BF16 data, padding or guards differ");
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue queue;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = queue.value;
  for (auto value : {0.0, -std::numeric_limits<double>::infinity()}) {
    exercise(ctx, 512, false, value);
    exercise(ctx, 674, true, value);
    exercise(ctx, 719, true, value);
    exercise(ctx, 1153, false, value);
  }
  std::cout << "BF16 masked rows PASS\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
