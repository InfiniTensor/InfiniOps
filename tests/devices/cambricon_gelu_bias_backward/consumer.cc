#include "device.h"
#include <infini/ops/contracts/bias_activation_backward.h>
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/sum.h>

#include <algorithm>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Bias = contracts::BiasActivationBackward;
using Gelu = contracts::GeluBackward;
using Sum = contracts::Sum;
using Word = std::uint16_t;
constexpr Word guard = 0x5a17;
constexpr auto bf = DataType::kBFloat16;

// Linear + exact GELU backward produces a 3-D dx consumed as [rows, cols]
// by the bias reduction. Use the installed Sum on independently constructed
// BF16 words as the oracle, without assuming a particular CNNL tree.
void verify(Context ctx, cnrtQueue_t other, std::size_t rows, std::size_t cols) {
  const auto n = rows * cols;
  const auto &reg = sdk::global_registry();
  Buffer dy((n + 4) * 2), pre(dy.bytes), dx(dy.bytes), db((cols + 4) * 2);
  Buffer oracle(dy.bytes), reference(db.bytes);
  auto view = [&](Buffer &buf, std::size_t off, Tensor::Shape shape) {
    return Tensor(static_cast<Word *>(buf.data) + off, shape, bf, ctx.device);
  };
  auto matrix = [&](Buffer &b, int off) { return view(b, off, {rows, cols}); };
  auto gelu = [&](int off) {
    return Gelu::Args{view(dy, off, {1, rows, cols}), view(pre, off, {1, rows, cols}),
                      view(dx, off, {1, rows, cols})};
  };
  auto sum = [&](Buffer &x, Buffer &out, int off) {
    return Sum::Args{matrix(x, off), view(out, off, {1, cols})};
  };
  Sum::Attrs attrs{std::vector<std::int64_t>{0}, true};
  auto g = reg.prepare<Gelu>(ctx, gelu(1), {false});
  auto s = reg.prepare<Sum>(ctx, sum(dx, db, 1), attrs);
  require(g.provider_id() == "cambricon.bang.gelu_backward", "unexpected GELU route");
  require(s.provider_id() == std::string("cambricon.cnnl.sum:") + Sum::hash, "unexpected Sum route");
  Buffer workspace(std::max(g.workspace_size_in_bytes(), s.workspace_size_in_bytes()));
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;
  for (int off : {1, 2}) {
    if (off == 2) ctx.stream = other;
    const auto a = matrix(dy, off), b = matrix(pre, off), y = matrix(dx, off);
    const auto z = view(db, off, {cols});
    auto valid = [&](Bias::Args args, int act = 0) {
      return Bias::validate(ctx, args, {act}, true).supported;
    };
    require(valid({a, b, y, z}) && valid({a, a, y, std::nullopt}), "valid binding rejected");
    require(!valid({a, b, a, z}) && !valid({a, b, matrix(pre, off + 1), z}) &&
                !valid({a, b, y, view(dx, off + 1, {cols})}) &&
                !valid({a, b, y, view(dy, off, {cols})}) &&
                !valid({a, b, y, view(db, off, {cols - 1})}) && !valid({a, b, y, z}, 3),
            "invalid bias binding accepted");

    std::vector<Word> upstream(n + 4, guard), saved(n + 4, guard), expected(n + 4, guard);
    std::vector<Word> blank(n + 4, guard), bias(cols + 4, guard);
    std::mt19937 rng(193 + off);
    for (std::size_t i = 0; i < n; ++i) {
      const auto row = i / cols, col = i % cols;
      // For pre = +/-0 the derivative is exactly 1/2. At pre = +10 it
      // rounds to 1 in FP32. Keep finite gradients normal after scaling.
      Word x = i % 3 == 0 ? 0x4120 : i % 3 == 1 ? 0x8000 : 0;
      Word v = (rng() & 0x83ffu) + 0x3c00u;
      switch (col % 16) {
      case 0: v = 0x8000; break;
      case 1: v = row == 0 ? 0x7f80 : 0xff80; break;
      case 2: v = row == rows - 1 ? 0xffc5 : 0; break;
      case 3: x = 0x7f81; break;
      case 4: v = row == rows - 1 ? 0x4000 : 0; x = 0; break;
      case 5: x = 0; v = row == 0 ? 0x4d80 : row == 2 ? 0xcd80 : row == 1 ? 0x4000 : 0; break;
      case 6: x = 0; v = row == 0 ? 0x4d80 : row == rows - 1 ? 0xcd80 : 0x4000; break;
      case 7: v = 0; break;
      }
      saved[off + i] = x;
      upstream[off + i] = v;
      Word value = v;
      if ((v & 0x7fff) > 0x7f80 || x == 0x7f81) value = 0x7fc0;
      else if (x != 0x4120 && (v & 0x7fff) && (v & 0x7fff) < 0x7f80) value -= 0x80;
      expected[off + i] = value;
    }
    dy.put(upstream);
    pre.put(saved);
    dx.put(blank);
    db.put(bias);
    oracle.put(expected);
    reference.put(bias);
    s.run(ctx, sum(oracle, reference, off));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    g.run(ctx, gelu(off));
    s.run(ctx, sum(dx, db, off));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto result = db.get<Word>();
    require(dy.get<Word>() == upstream && pre.get<Word>() == saved, "changed inputs");
    require(dx.get<Word>() == expected && oracle.get<Word>() == expected, "wrong BF16 dx");
    require(result == reference.get<Word>(), "wrong dbias");
    require(result[off + 4] == 0x3f80 && result[off + 7] == 0, "missing final row or zero");
    for (std::size_t i = 0; i < result.size(); ++i)
      if (i < std::size_t(off) || i >= off + cols) require(result[i] == guard, "dbias overrun");
    std::cout << "PASS " << rows << 'x' << cols << " offset=" << off
              << " cancellation BF16 " << std::hex << result[off + 5] << ' '
              << result[off + 6] << std::dec << '\n';
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  verify(ctx, second.value, 1025, 4096);
  verify(ctx, second.value, 576, 4096);
  verify(ctx, second.value, 17, 257);
  verify(ctx, second.value, 15, 257);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
