// MLU590-M9D / CNNL 2.2.14. Assemble cnnl/pointwise_ops,
// bang/silu_backward_ordered and the original bang/ops strided leaf.
#include "device.h"
#include <infini/ops/contracts/silu_backward.h>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Word = std::uint16_t;
using Op = contracts::SiluBackward;
constexpr auto bf = DataType::kBFloat16;
const Policy strided{"cambricon_bang.cambricon.activation.silu_backward.strided"};
const Policy ordered{"cambricon.bang.silu_backward.ordered"};

void exercise(Context ctx, Queue &other, int rows, int width, bool transpose, int gap) {
  const int pitch = width + 3, count = rows * width;
  const int rs = transpose ? 1 : width + gap, cs = transpose ? rows + gap : 1;
  const int size = (rows - 1) * rs + (width - 1) * cs + 1;
  const Word guard = 0x55aa;
  Buffer x((rows * pitch + 160) * 2), g((size + 160) * 2), out((count + 160) * 2);
  Buffer dense_x(out.bytes), dense_g(out.bytes), ref(out.bytes);
  const Tensor::Shape shape{1, std::size_t(rows), std::size_t(width)};
  auto bind = [&](int h, bool dense) {
    auto view = [&](Buffer &b, int row, int col) {
      return Tensor(static_cast<Word *>(b.data) + h, shape, bf, ctx.device,
                    {row == 1 ? width * col : rows * row, row, col});
    };
    return dense ? Op::Args{view(dense_g, width, 1), view(dense_x, width, 1), view(ref, width, 1)}
                 : Op::Args{view(g, rs, cs), view(x, pitch, 1), view(out, width, 1)};
  };
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare_for<Op>(ctx, bind(64, false), {}, sdk::Use::Retained);
  auto dense = reg.prepare_for<Op>(ctx, bind(64, true), {}, sdk::Use::Retained);
  auto old = reg.prepare_for<Op>(ctx, bind(64, false), {}, sdk::Use::Cached, strided);
  require(plan.provider_id() == ordered.provider_id && old.provider_id() == strided.provider_id,
          "unexpected cropped route");
  require(dense.provider_id() == std::string("cambricon.cnnl.silu_backward:") + Op::hash,
          "unexpected dense route");
  require(!plan.workspace_size_in_bytes() && !old.workspace_size_in_bytes() &&
          !dense.workspace_size_in_bytes(), "unexpected workspace");

  for (int h : {64, 1}) {
    if (h == 1) ctx.stream = other.value;
    std::vector<Word> input(x.bytes / 2, guard), grad(g.bytes / 2, guard);
    std::vector<Word> poison(out.bytes / 2, guard), flat_x(poison), flat_g(poison);
    for (int i = 0; i < count; ++i) {
      Word a = Word(i), b = Word(i * 40503u + 133u);
      // Distinguish gradient multiplication order, FP32 exp and NaN encoding.
      if (i == 0) { a = 0x3c00; b = 0x3640; }
      if (i == 1) { a = 0xc109; b = 0xb893; }
      if (i == 2) { a = 0xc23f; b = 0x1f80; }
      if (i == 3) { a = 0x7f80; b = 0x3f80; }
      input[h + i / width * pitch + i % width] = flat_x[h + i] = a;
      grad[h + i / width * rs + i % width * cs] = flat_g[h + i] = b;
    }
    x.put(input);
    g.put(grad);
    dense_x.put(flat_x);
    dense_g.put(flat_g);
    out.put(poison);
    ref.put(poison);
    const auto args = bind(h, false);
    require(!plan.run_if_supported(ctx, {args.grad_output, args.input, args.input}, {}),
            "accepted aliased output");
    dense.run(ctx, bind(h, true));
    plan.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto gold = ref.get<Word>();
    require(gold[h] == 0x35c2 && gold[h + 1] == 0x33da &&
            gold[h + 2] == 0x8032 && gold[h + 3] == 0x7f81, "dense reference changed");
    for (int i = 0; i < count + 160; ++i)
      if (i < h || i >= h + count) require(gold[i] == guard, "reference guard");
    require(out.get<Word>() == gold, "ordered output or guard mismatch");
    old.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto pinned = out.get<Word>();
    require(pinned[h] == 0x35c1 && pinned[h + 2] == 0x8033 && pinned[h + 3] == 0x7fc0,
            "pinned strided arithmetic changed");
    require(x.get<Word>() == input && g.get<Word>() == grad &&
            dense_x.get<Word>() == flat_x && dense_g.get<Word>() == flat_g, "source mutation");
  }
}

void limits(const Context &ctx) {
  const auto &reg = sdk::global_registry();
  auto accepts = [&](std::size_t rows, std::size_t width) {
    const Tensor::Shape shape{1, rows, width};
    const int pitch = int(width) + 3;
    Tensor x(nullptr, shape, bf, ctx.device, {int(rows) * pitch, pitch, 1});
    Tensor dense(nullptr, shape, bf, ctx.device);
    return bool(reg.can_prepare<Op>(ctx, {dense, x, dense}, {}, ordered));
  };
  require(!accepts(31, 256) && !accepts(65, 63) && !accepts(32, 64) &&
          !accepts(65, 1025) && !accepts(10240, 410) && accepts(10240, 409),
          "incorrect shape or indexing domain");
}
} // namespace

int main() {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  limits(ctx);
  for (int width : {64, 65, 128, 137, 153, 155, 186, 221, 283, 511, 512, 513, 1023, 1024}) {
    exercise(ctx, second, 65, width, false, 5);
    exercise(ctx, second, 65, width, true, 7);
  }
  exercise(ctx, second, 10240, 186, true, 0);
  std::cout << "PASS ordered SiLU backward, dense parity, pinned strided, tails, rebind, bounds\n";
}
