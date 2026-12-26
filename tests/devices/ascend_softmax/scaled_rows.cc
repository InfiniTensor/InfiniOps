// Check the safe composition separately. All-masked, +inf and NaN rows are
// outside the data domain of ScaledMaskedSoftmax.Additive.out.
#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/cast.h>
#include <infini/ops/contracts/clamp_scalar.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/masked_fill_scalar.h>
#include <infini/ops/contracts/max_dim.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/softmax.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
constexpr float inf = std::numeric_limits<float>::infinity();

float widen(Word x) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Word round_bf(float x) {
  if (std::isnan(x)) return 0x7fc0;
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return Word((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

void exercise(Device device, unsigned heads, unsigned q, unsigned w, float factor) {
  const unsigned rows = heads * q, n = rows * w, area = q * w;
  Stream first, second;
  Context c(device);
  c.stream = first.value;
  std::vector<Word> x(n + 2), m(area + 2);
  for (unsigned r = 0; r < q; ++r) {
    for (unsigned j = 0; j < w; ++j) {
      auto k = r * w + j;
      m[k] = round_bf(j > r && r % 7 == 6 ? -inf : (int(j % 17) - 8) / 16.f);
      if (r % 257 < 4) m[k] = 0xff80;
      if (r % 257 == 1 && !j) m[k] = 0x7fc1;
      if (r % 257 == 2 && j == w - 1) m[k] = 0x7f80;
      if (r % 257 == 3 && j == w - 1) m[k] = 0;
      for (unsigned h = 0; h < heads; ++h) {
        auto &v = x[h * area + k];
        v = round_bf((int((k * 127 + h * 37) % 2003) - 1001) / 64.f);
        if (r % 257 == 4 && j == w - 1) v = 0xffc1;
        if (r % 257 == 5) v = j % 2 ? 0x8000 : 0;
      }
    }
  }
  Buffer<Word> input(first.value, x), mask(first.value, m), scale(first.value, {round_bf(factor)});
  Buffer<Word> scaled(first.value, std::vector<Word>(n + 2, 7));
  Buffer<Word> added(first.value, std::vector<Word>(n + 2, 7));
  Buffer<Word> prob(first.value, std::vector<Word>(n + 2, 7));
  Buffer<float> logits(first.value, std::vector<float>(n + 2, 17));
  Buffer<float> saved(first.value, std::vector<float>(n + 2, 17));
  Buffer<float> max(first.value, std::vector<float>(rows)), clip(first.value, std::vector<float>(rows));
  Buffer<int64_t> index(first.value, std::vector<int64_t>(rows));
  Buffer<uint8_t> flags(first.value, std::vector<uint8_t>(rows, 2));
  Buffer<uint8_t> scratch(first.value, std::vector<uint8_t>(size_t(n) * 5));
  c.workspace = const_cast<void *>(scratch.view(device, {size_t(n) * 5}, DataType::kBool).data());
  c.workspace_size_in_bytes = size_t(n) * 5;
  auto view = [&](const auto &buf, Tensor::Shape shape, DataType type, unsigned offset) {
    auto t = buf.view(device, shape, type);
    auto base = static_cast<char *>(const_cast<void *>(t.data()));
    return Tensor(base + offset * t.element_size(), shape, type, device);
  };
  const Tensor::Shape shape{1, heads, q, w};
  const auto alpha = scale.view(device, {1}, bf);
  const auto hi = max.view(device, {rows, 1}, fp), clipped = clip.view(device, {rows, 1}, fp);
  const auto idx = index.view(device, {rows, 1}, DataType::kInt64);
  const auto flag = flags.view(device, {rows, 1}, DataType::kBool);
  auto soft = functional::prepare_softmax(c, logits.view(device, shape, fp), saved.view(device, shape, fp));
  auto cast = functional::prepare_cast(c, saved.view(device, shape, fp), prob.view(device, shape, bf));
  for (unsigned off : {0u, 1u}) {
    c.stream = off ? second.value : first.value;
    const auto a = view(input, shape, bf, off), b = view(mask, {1, 1, q, w}, bf, off);
    const auto s = view(scaled, shape, bf, off), t = view(added, shape, bf, off);
    const auto z = view(logits, shape, fp, off), p = view(saved, shape, fp, off);
    const auto y = view(prob, shape, bf, off);
    const auto flat = view(logits, {rows, w}, fp, off), out = view(saved, {rows, w}, fp, off);
    // Add owns its preparation stream. Rebind the Softmax and Cast plans.
    auto mul = functional::prepare_mul(c, a, alpha, s);
    auto add = functional::prepare_add(c, s, b, t);
    auto promote = functional::prepare_cast(c, t, z);
    auto reduce = functional::prepare_max_dim(c, flat, hi, idx, {-1, true});
    auto clamp = functional::prepare_clamp_scalar(c, hi, clipped, {-inf, 0.});
    auto test = functional::prepare_is_inf(c, clipped, flag);
    auto fill = functional::prepare_masked_fill_scalar(c, out, flag, out, {0.});
    const auto bad = Tensor(static_cast<char *>(const_cast<void *>(p.data())) + 1, shape, fp, device);
    require(!soft.run_if_supported(c, {z, z}, {-1}) &&
            !soft.run_if_supported(c, {z, view(logits, shape, fp, off + 1)}, {-1}) &&
            !soft.run_if_supported(c, {z, bad}, {-1}), "illegal Softmax binding");
    std::cout << "routes " << mul.provider_id() << " " << add.provider_id() << " "
              << promote.provider_id() << " " << soft.provider_id() << " " << reduce.provider_id()
              << " " << clamp.provider_id() << " " << test.provider_id() << " " << fill.provider_id()
              << " " << cast.provider_id() << std::endl;
    mul.call(c, {a, alpha, s});
    add.call(c, {s, b, t});
    promote.call(c, {t, z});
    soft.call(c, {z, p});
    reduce.call(c, {flat, hi, idx});
    clamp.call(c, {hi, clipped});
    test.call(c, {clipped, flag});
    fill.call(c, {out, flag, out});
    cast.call(c, {p, y});
    check(rt::StreamSynchronize(c.stream), "finish safe composition");
    const auto actual = saved.read(), scores = logits.read();
    const auto bits = prob.read(), products = scaled.read(), sums = added.read();
    const auto pred = flags.read();
    input.compare(x);
    mask.compare(m);
    scale.compare({round_bf(factor)});
    require(actual.back() == 17 && scores.back() == 17 && bits.back() == 7 &&
            products.back() == 7 && sums.back() == 7, "overwritten tail");
    for (unsigned r = 0; r < rows; ++r) {
      float high = -inf;
      bool nan = false;
      unsigned base = off + r * w;
      for (unsigned j = 0; j < w; ++j) {
        unsigned k = base + j;
        auto product = round_bf(widen(x[k]) * factor);
        auto sum = round_bf(widen(product) + widen(m[off + (r % q) * w + j]));
        require(product == products[k] || (std::isnan(widen(product)) && std::isnan(widen(products[k]))),
                "first BF16 rounding");
        if (std::isnan(widen(sum))) {
          nan = true;
          require(std::isnan(widen(sums[k])) && std::isnan(scores[k]), "lost NaN");
        } else {
          require(sum == sums[k] && scores[k] == widen(sum), "second BF16 rounding");
          high = std::max(high, scores[k]);
        }
      }
      bool hidden = !nan && high == -inf;
      require(pred[r] == hidden, "all-masked predicate");
      double total = 0.;
      if (std::isfinite(high) && !nan)
        for (unsigned j = 0; j < w; ++j) total += std::exp(double(scores[base + j]) - high);
      for (unsigned j = 0; j < w; ++j) {
        unsigned k = base + j;
        if (nan || high == inf) {
          require(std::isnan(actual[k]) && std::isnan(widen(bits[k])), "expected NaN propagation");
        } else {
          double ref = hidden ? 0. : std::exp(double(scores[k]) - high) / total;
          require(std::abs(actual[k] - ref) <= 2.e-6 + 2.e-5 * ref, "saved probability");
          require(bits[k] == round_bf(actual[k]), "BF16 probability");
          if (hidden) require(actual[k] == 0 && !std::signbit(actual[k]), "masked row must be +0");
        }
      }
    }
    std::cout << "PASS rows=" << rows << " width=" << w << " offset=" << off << std::endl;
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass isolated device index");
    auto device = select_device(std::stoi(argv[1]));
    for (auto w : {1025u, 4095u, 4096u, 4097u}) exercise(device, 2, 19, w, .375f);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
