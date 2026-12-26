#include "device.h"
#include <infini/ops/contracts/softmax_backward.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::SoftmaxBackward;
using Word = std::uint16_t;
const Policy ordered{"cambricon_bang.cambricon.reduction.softmax_backward.strided"};
const Device device(Device::Type::kCambricon, 0);

void exercise(const sdk::Registry &registry, Context &ctx, int rows, int width, int dim) {
  // Leave guards on both sides of every tensor, including partial last tiles.
  constexpr int pad = 3;
  constexpr Word guard = 0xdead;
  const std::size_t size = std::size_t(rows) * width + 2 * pad;
  std::vector<Word> grad(size, guard), prob(size, guard), init(size, guard);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < width; ++c) {
      const int i = pad + r * width + c;
      grad[i] = Word((i * 43 % 513) + 0x3e00 + ((i % 3) ? 0 : 0x8000));
      prob[i] = Word(0x3a00 + (i * 37 % 127));
      switch (r % 11) {
      case 0:
        // 2^24 + 1 rounds back to 2^24 on every iteration. Cancellation
        // at the last column leaves +0, unlike a tree reduction.
        grad[i] = c == 0 ? 0x4b80 : c == width - 1 ? 0xcb80 : 0x3f80;
        prob[i] = 0x3f80;
        break;
      case 1: grad[i] = 0x8000; break;
      case 2: if (c == width - 1) grad[i] = 0x7f80; break;
      case 3: if (c == width / 2) prob[i] = 0xffc2; break;
      case 4: if (c == 0) grad[i] = 0xff80; break;
      case 5: prob[i] = c == width - 1 ? 0x3f80 : 0; break;
      case 6: grad[i] = Word(i & 0x807f); break;
      case 7: grad[i] = Word(i); prob[i] = Word(i * 13); break;
      }
    }
  }

  Buffer g(size * sizeof(Word)), p(g.bytes), result(g.bytes), scalar(g.bytes);
  g.put(grad);
  p.put(prob);
  result.put(init);
  scalar.put(init);
  auto args = [&](Buffer &target, int row, int count) {
    auto view = [&](Buffer &b) {
      return Tensor(static_cast<Word *>(b.data) + pad + row * width,
                    {1, 1, std::size_t(count), std::size_t(width)}, DataType::kBFloat16, device);
    };
    return Op::Args{view(g), view(p), view(target)};
  };
  auto full = args(result, 0, rows);
  auto plan = registry.prepare<Op>(ctx, full, {dim}, ordered);
  plan.run(ctx, full);
  // Small groups always use the scalar FP32 accumulator. Compare storage
  // bits on the same device, including NaN payloads and signed zeros.
  for (int r = 0; r < rows; r += 511) {
    auto chunk = args(scalar, r, std::min(511, rows - r));
    registry.prepare<Op>(ctx, chunk, {dim}, ordered).run(ctx, chunk);
  }
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  const auto got = result.get<Word>();
  require(got == scalar.get<Word>(), "ordered softmax backward differs from scalar rows");
  for (int r = 0; r < rows; r += 11)
    require(got[pad + r * width + 1] == 0x3f80, "FP32 cancellation order changed");
  for (int i = 0; i < pad; ++i)
    require(got[i] == guard && got[size - 1 - i] == guard, "output guard changed");
  require(g.get<Word>() == grad && p.get<Word>() == prob, "softmax backward input changed");
  std::cout << "PASS " << rows << "x" << width << " dim=" << dim << " " << plan.provider_id() << '\n';
}

void check_strided_fallback(const sdk::Registry &registry, Context &ctx) {
  // Axis 0, with a sentinel after each row. For p = 1/2 and dy = [1,2],
  // each independent column has the exact gradient [-1/4,1/4].
  constexpr Word guard = 0xdead;
  constexpr int width = 1025, pitch = width + 1;
  std::vector<Word> grad(2 * pitch, 0x3f80), prob(2 * pitch, 0x3f00), init(2 * pitch, guard);
  std::fill_n(grad.begin() + pitch, width, 0x4000);
  Buffer g(grad.size() * sizeof(Word)), p(g.bytes), dst(g.bytes);
  g.put(grad);
  p.put(prob);
  dst.put(init);
  auto view = [&](Buffer &b) {
    return Tensor(b.data, {2, width}, DataType::kBFloat16, device, {pitch, 1});
  };
  Op::Args args{view(g), view(p), view(dst)};
  auto plan = registry.prepare<Op>(ctx, args, {0}, ordered);
  plan.run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto got = dst.get<Word>();
  for (int i = 0; i < width; ++i)
    require(got[i] == 0xbe80 && got[pitch + i] == 0x3e80, "strided gradient mismatch");
  require(got[width] == guard && got.back() == guard, "row padding changed");
  std::cout << "PASS padded axis 0 fallback" << std::endl;
}
} // namespace

int main() try {
  use_isolated_card();
  Queue q;
  Context ctx(device);
  ctx.stream = q.value;
  const auto &registry = sdk::global_registry();
  check_strided_fallback(registry, ctx);
  for (int rows : {1023, 1024, 1025, 1055, 1056, 2049, 16400})
    exercise(registry, ctx, rows, 1025, rows % 2 ? -1 : 3);
  for (int width : {1024, 1026, 4096})
    exercise(registry, ctx, 1025, width, -1);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
