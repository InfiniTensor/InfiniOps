// Standalone consumer of the native Cambricon package on MLU590-M9D.
#include "device.h"
#include <infini/ops/contracts/rms_norm.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::RmsNorm;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t width = 5120;
const std::string pilot = std::string("pilot.cambricon.rms_norm.0:") + Op::hash;

Word narrow(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(f));
  return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float widen(Word w) {
  std::uint32_t bits = std::uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

void selection(Context ctx) {
  const auto &reg = sdk::global_registry();
  auto args = [&](Tensor::Shape shape, DataType type, DataType weight) {
    Tensor x(nullptr, shape, type, ctx.device);
    return Op::Args{x, Tensor(nullptr, {shape.back()}, weight, ctx.device), x};
  };
  const auto large = args({8192, width}, bf, bf);
  auto fast = reg.prepare<Op>(ctx, large, {});
  require(fast.provider_id() == pilot && fast.workspace_size_in_bytes() == 0,
          "resident kernel was not selected at the upper bound");
  for (const auto &a : {args({2, 128}, bf, bf), args({2, 2, 128}, bf, bf),
                        args({2, width}, DataType::kFloat16, DataType::kFloat16),
                        args({2, width}, DataType::kFloat32, bf)})
    require(reg.prepare<Op>(ctx, a, {}).workspace_size_in_bytes() != 0,
            "expected the original metadata workspace");
  const auto dense = args({2, width}, bf, bf);
  const Op::Args padded{Tensor(nullptr, {2, width}, bf, ctx.device, {width + 1, 1}),
                        dense.weight, dense.out};
  for (const auto &a : {padded, args({0, width}, bf, bf), args({8193, width}, bf, bf),
                        args({2, 3584}, bf, bf), args({2, 4096}, bf, bf),
                        args({1, 2, width}, bf, bf), args({2, width}, bf, DataType::kFloat32)})
    require(!reg.can_prepare<Op>(ctx, a, {}), "unexpected expansion of pilot domain");
  for (float eps : {-1.f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()})
    require(!reg.can_prepare<Op>(ctx, large, {eps}), "invalid eps accepted");
  ctx.stream = nullptr;
  require(reg.prepare<Op>(ctx, large, {}).workspace_size_in_bytes() != 0,
          "null queue selected resident kernel");
}

void exercise(Context ctx, cnrtQueue_t other, std::size_t rows, float eps) {
  const auto count = rows * width;
  constexpr Word guard = 0xc214;
  std::vector<Word> x(count + 4, guard), w(width + 4, guard), y(count + 4, guard);
  Buffer input(x.size() * 2), weight(w.size() * 2), output(y.size() * 2);
  auto matrix = [&](Buffer &b, std::size_t off) {
    return Tensor(static_cast<Word *>(b.data) + off, {rows, width}, bf, ctx.device);
  };
  auto args = [&](std::size_t off) {
    return Op::Args{matrix(input, off),
                    Tensor(static_cast<Word *>(weight.data) + off, {width}, bf, ctx.device),
                    matrix(output, off)};
  };
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare_for<Op>(ctx, args(0), {eps}, sdk::Use::Cached);
  require(plan.provider_id() == pilot && !plan.workspace_size_in_bytes(), "wrong cached plan");
  for (std::size_t off : {0, 1, 2, 3}) {
    const bool inplace = off == 1;
    if (off) ctx.stream = other;
    for (std::size_t j = 0; j < width; ++j)
      w[off + j] = narrow((int((13 * j + off) % 61) - 30) / 16.f);
    if (off == 2) {
      w[off] = 0x7fc0;
      w[off + 1] = 0x7f80;
      w[off + 2] = 0xff80;
      w[off + 3] = 0x8000;
    }
    for (std::size_t i = 0; i < count; ++i) {
      const auto row = i / width;
      float v = (int((7 * i + 11 * row + off) % 47) - 23) / 8.f;
      if (row == 1) v = 0.f;
      if (i == 2 * width) v = 0x1p100f;
      if (i == 3 * width) v = std::numeric_limits<float>::infinity();
      if (i == 4 * width) v = std::numeric_limits<float>::quiet_NaN();
      x[off + i] = narrow(v);
    }
    if (off == 3) {
      // Row 0 has exact sum of squares 5623.25. Column 1 lands on a
      // BF16 midpoint only when the FP32 weight product comes first.
      for (std::size_t j = 0; j < width; ++j)
        x[off + j] = narrow(j < 244 ? 1.75f : 1.f);
      w[off + 1] = narrow(0.81640625f);
      // Row 2, column 0 has finite x = w = 2^100. Both x*x and x*w
      // overflow, so scaling the weight product by zero must yield NaN.
      w[off] = narrow(0x1p100f);
    }
    input.put(x);
    weight.put(w);
    output.put(y);
    auto a = args(off);
    auto no_queue = ctx;
    no_queue.stream = nullptr;
    require(!plan.run_if_supported(no_queue, a, {eps}) &&
                !plan.run_if_supported(ctx, {a.input, Tensor(nullptr, {width}, bf, ctx.device),
                                             a.out}, {eps}) &&
                !plan.run_if_supported(ctx, a, {eps + 1.f}) &&
                !plan.run_if_supported(ctx, {a.input, a.weight, matrix(input, off + 1)}, {eps}) &&
                !plan.run_if_supported(ctx, {a.input, Tensor(output.data, {width}, bf, ctx.device),
                                             a.out}, {eps}),
            "invalid binding accepted");
    plan.run(ctx, {a.input, a.weight, inplace ? a.input : a.out});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(weight.get<Word>() == w && (inplace ? output.get<Word>() == y : input.get<Word>() == x),
            "read-only storage changed");
    const auto result = (inplace ? input : output).get<Word>();
    if (off == 3) {
      if (rows > 2)
        require(std::isnan(widen(result[off + 2 * width])), "weight overflow lost NaN");
      if (eps == 1.e-6f)
        require(result[off + 1] == 0x3fae, "weight product changed BF16 tie");
    }
    const auto &before = inplace ? x : y;
    for (std::size_t i = 0; i < 4; ++i) {
      const auto k = i < off ? i : count + i;
      require(result[k] == before[k], "guard changed");
    }
    for (std::size_t r = 0; r < rows; ++r) {
      const auto start = off + r * width;
      float sum = 0;
      for (std::size_t j = 0; j < width; ++j) {
        const auto v = widen(x[start + j]);
        sum += v * v;
      }
      const float scale = 1.f / std::sqrt(sum / float(width) + eps);
      for (std::size_t j = 0; j < width; ++j) {
        const float ref = (widen(x[start + j]) * widen(w[off + j])) * scale;
        const auto got = result[start + j];
        require(std::isnan(ref) ? std::isnan(widen(got)) : got == narrow(ref),
                "plain BF16 mismatch");
      }
    }
  }
  std::cout << "PASS plain RMSNorm rows=" << rows << " eps=" << eps << '\n';
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set the approved physical PCI address");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  selection(ctx);
  for (auto rows : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513, 1095})
    exercise(ctx, second.value, rows, 1.e-6f);
  exercise(ctx, second.value, 261, 0.f);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
