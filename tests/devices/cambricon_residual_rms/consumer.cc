// Standalone next consumer for common/aten/operators with Cambricon BANG.
// Set INFINIOPS_TEST_CAMBRICON_PCI and expose only that card.
#include "device.h"
#include <infini/ops/contracts/residual_rms_norm.h>

#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::ResidualRmsNorm;
using Word = std::uint16_t;

Word bf16(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float widen(Word b) {
  std::uint32_t bits = std::uint32_t(b) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

void exercise(const sdk::Registry &registry, std::size_t rows, int mode) {
  constexpr std::size_t width = 4096;
  constexpr auto bf = DataType::kBFloat16;
  constexpr float eps = 1.e-6f;
  const auto count = rows * width;
  const Device device(Device::Type::kCambricon, 0);
  Context ctx(device);
  Queue first, second;
  ctx.stream = first.value;
  std::vector<Word> x(count), skip(count), w(width);
  std::vector<Word> guard(count + 4, bf16(-37.f));
  std::vector<float> stats(rows + 4, -37.f);
  Buffer a(count * 2), b(count * 2), weights(width * 2);
  Buffer sums(guard.size() * 2), out(sums.bytes), inv(stats.size() * 4);
  auto matrix = [&](Buffer &buf, int offset = 0) {
    return Tensor(static_cast<Word *>(buf.data) + offset, {rows, width}, bf, device);
  };
  Tensor weight(weights.data, {width}, bf, device);
  auto args = [&](int offset) {
    return Op::Args{matrix(a), matrix(b), weight, matrix(sums, offset), matrix(out, offset),
                    Tensor(static_cast<float *>(inv.data) + offset, {rows}, DataType::kFloat32, device)};
  };
  auto plan = registry.prepare<Op>(ctx, args(0), {eps, mode});
  for (int offset : {0, 1}) {
    ctx.stream = offset ? second.value : first.value;
    // Half-ULP ties, including both even and odd BF16 significands.
    for (std::size_t i = 0; i < count; ++i) {
      x[i] = Word(0x3f80 + (i + i / width + offset) % 16);
      skip[i] = bf16(i % 3 ? 0x1p-8f : -0x1p-8f);
    }
    for (std::size_t j = 0; j < width; ++j)
      w[j] = bf16((int(j % 29) - 14) / 11.f);
    a.put(x);
    b.put(skip);
    weights.put(w);
    sums.put(guard);
    out.put(guard);
    inv.put(stats);
    auto v = args(offset);
    require(!plan.run_if_supported(ctx, {v.x, v.skip, v.w, v.x, v.y, v.r}, {eps, mode}) &&
                !plan.run_if_supported(ctx, {v.x, v.skip, v.w, v.sum, v.sum, v.r}, {eps, mode}),
            "overlapping residual output accepted");
    plan.run(ctx, v);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(a.get<Word>() == x && b.get<Word>() == skip && weights.get<Word>() == w,
            "read-only input changed");
    auto s = sums.get<Word>(), y = out.get<Word>();
    auto r = inv.get<float>();
    for (std::size_t row = 0; row < rows; ++row) {
      double squares = 0;
      for (std::size_t j = 0; j < width; ++j) {
        auto i = row * width + j;
        Word expected = bf16(widen(x[i]) + widen(skip[i]));
        require(s[i + offset] == expected, "residual sum rounding");
        float z = widen(expected);
        squares += double(z) * z;
        float u = z * r[row + offset], gamma = widen(w[j]);
        Word value = bf16(mode ? u * (1.f + gamma) : widen(bf16(u)) * gamma);
        require(y[i + offset] == value, "affine rounding");
      }
      double ref = 1. / std::sqrt(squares / width + eps);
      require(std::abs(r[row + offset] - ref) <= 2.e-6 * ref, "inverse RMS");
    }
    for (std::size_t i = 0; i < 4; ++i) {
      auto j = i < std::size_t(offset) ? i : count + i;
      auto k = i < std::size_t(offset) ? i : rows + i;
      require(s[j] == guard[j] && y[j] == guard[j] && r[k] == stats[k], "output guard");
    }
  }
  std::cout << "PASS residual RMS " << rows << " mode " << mode << std::endl;
}
} // namespace

int main() {
  use_isolated_card();
  for (auto rows : {255, 256, 257, 330, 683, 716, 1025})
    for (int mode : {0, 1})
      exercise(sdk::global_registry(), rows, mode);
}
