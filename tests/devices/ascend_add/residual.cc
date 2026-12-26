#include <infini/ops/contracts/add.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using C = contracts::Add;
using Words = std::vector<uint16_t>;
const Policy variant{"ascend_vector.ascend.arithmetic.add.residual"};
const std::string baseline = std::string("pilot.ascend.add.0:") + C::hash;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat16;
constexpr size_t guard = 16;

enum Layout { Dense, Vector, Single, Expanded };
struct Case {
  size_t rows, width;
  Layout layout;
  double alpha;
  DataType dtype;
  size_t n() const { return rows * width; }
  size_t m() const { return layout == Dense ? n() : width; }
};

// Finite test domain only. Inputs are exact binary fractions. Scale and sum
// in double, independently quantize once with round-to-nearest-even.
uint16_t encode(double x, DataType dtype) {
  if (!x) return 0;
  const int p = dtype == bf ? 7 : 10;
  const int bias = dtype == bf ? 127 : 15;
  int e;
  double f = std::frexp(std::abs(x), &e);
  require(e - 1 + bias > 0 && e - 1 <= bias, "outside normal test range");
  int mantissa = int(std::nearbyint((2 * f - 1) * (1 << p)));
  return (x < 0 ? 0x8000 : 0) | (((e - 1 + bias) << p) + mantissa);
}

double value(size_t i, uint32_t seed) {
  uint32_t x = uint32_t(i) + seed * 0x73425U;
  x = (x ^ (x >> 16)) * 0x7feb352dU;
  x = (x ^ (x >> 15)) * 0x846ca68bU;
  return (int((x ^ (x >> 16)) % 511) - 255) / 128.;
}

Words fill(size_t n, uint32_t seed, DataType type) {
  Words data(n + guard * 2, 0xa55a);
  if (seed)
    for (size_t i = 0; i < n; ++i) data[guard + i] = encode(value(i, seed), type);
  return data;
}

struct Sample {
  Case c;
  uint32_t seed;
  Buffer<uint16_t> x, b, y;
  Tensor a, other, out;

  Sample(const Context &ctx, Case config, uint32_t s)
      : c(config), seed(s), x(ctx.stream, fill(c.n(), s, c.dtype)),
        b(ctx.stream, fill(c.m(), s + 1, c.dtype)), y(ctx.stream, fill(c.n(), 0, c.dtype)),
        a(x.view(ctx.device, {c.rows, c.width}, c.dtype)),
        other([&] {
          if (c.layout == Vector) return b.view(ctx.device, {c.width}, c.dtype);
          auto view = b.view(ctx.device, {c.layout == Dense ? c.rows : 1, c.width}, c.dtype);
          if (c.layout == Expanded)
            return Tensor(view.data(), {c.rows, c.width}, c.dtype, ctx.device, {0, 1});
          return view;
        }()),
        out(y.view(ctx.device, {c.rows, c.width}, c.dtype)) {
    for (auto *t : {&a, &other, &out})
      t->data() = static_cast<uint16_t *>(t->data()) + guard;
  }
  C::Args args() const { return {a, other, out}; }
  Words expected() const {
    Words ref = fill(c.n(), 0, c.dtype);
    for (size_t i = 0; i < c.n(); ++i)
      ref[guard + i] = encode(value(i, seed) + c.alpha * value(i % c.m(), seed + 1), c.dtype);
    return ref;
  }
  void verify(int alias = 0) const {
    auto ref = expected();
    auto result = (alias == 1 ? x : alias == 2 ? b : y).read();
    for (size_t i = 0; i < ref.size(); ++i)
      if (ref[i] != result[i])
        throw std::runtime_error("FP64 mismatch at storage index " + std::to_string(i) +
                                 " expected=" + std::to_string(ref[i]) +
                                 " got=" + std::to_string(result[i]));
    if (alias != 1) x.compare(fill(c.n(), seed, c.dtype));
    if (alias != 2) b.compare(fill(c.m(), seed + 1, c.dtype));
    if (alias) y.compare(fill(c.n(), 0, c.dtype));
  }
};

auto prepare(const Context &ctx, const Sample &s, bool candidate) {
  auto plan = functional::prepare_add(ctx, s.a, s.other, s.out, {s.c.alpha},
                                      candidate ? variant : Policy{});
  require(plan.provider_id() == (candidate ? variant.provider_id : baseline), "wrong Add route");
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected Add resources");
  return plan;
}

// The current ACLNN path may round the scaled tensor before the sum.
// Record its independent error count without treating any differences as
// speedups. The widened variant must match the one-round reference.
void scaling(const Context &ctx, DataType type) {
  for (bool fast : {false, true}) {
    Sample s(ctx, {17, 1152, Dense, 1.5, type}, 27);
    auto p = prepare(ctx, s, fast);
    p.run(ctx, s.args());
    auto result = s.y.read();
    auto ref = s.expected();
    size_t mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) mismatches += result[i] != ref[i];
    std::cout << "SCALE_1.5_FP64 dtype=" << int(type) << " candidate=" << fast
              << " differences=" << mismatches << '/' << s.c.n() << '\n';
    if (fast) {
      s.verify();
    } else if (type == bf) {
      size_t staged = 0;
      for (size_t i = 0; i < s.c.n(); ++i) {
        // In this input range a BF16 product has a seven-bit fraction
        // and a normal exponent, except for the exact zero case.
        double product = s.c.alpha * value(i, s.seed + 1);
        if (product) {
          const int shift = 7 - std::ilogb(std::abs(product));
          product = std::ldexp(std::nearbyint(std::ldexp(product, shift)), -shift);
        }
        staged += result[guard + i] != encode(value(i, s.seed) + product, type);
      }
      std::cout << "SCALE_1.5_BF16_STAGED original differences=" << staged << '\n';
    }
  }
}

void special(const Context &ctx, DataType type) {
  const uint16_t inf = type == bf ? 0x7f80 : 0x7c00;
  const uint16_t neg = inf | 0x8000;
  const uint16_t nan = inf | (type == bf ? 0x40 : 0x200);
  const uint16_t max = inf - 1;
  // Include infinities, quiet NaNs, exact cancellation and signed zeros.
  Words a{inf, neg, nan, 0, 0x8000, max, max, inf};
  Words b{neg, 0, inf, 0x8000, 0x8000, max, uint16_t(max | 0x8000), inf};
  Words ref{nan, neg, nan, 0, 0x8000, inf, 0, inf};
  Words x(1024), y(1024), z(1024, 0xa55a);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = a[i % a.size()];
    y[i] = b[i % b.size()];
  }
  Buffer<uint16_t> lhs(ctx.stream, x), rhs(ctx.stream, y);
  auto left = lhs.view(ctx.device, {1, 1024}, type);
  auto right = rhs.view(ctx.device, {1024}, type);
  for (bool fast : {false, true}) {
    Buffer<uint16_t> out(ctx.stream, z);
    auto result = out.view(ctx.device, {1, 1024}, type);
    auto p = functional::prepare_add(ctx, left, right, result, {}, fast ? variant : Policy{});
    p.run(ctx, {left, right, result});
    auto got = out.read();
    for (size_t i = 0; i < got.size(); ++i) {
      auto expected = ref[i % ref.size()];
      require(expected == nan ? (got[i] & 0x7fff) > inf : got[i] == expected,
              "special value mismatch");
    }
    std::cout << "PASS special dtype=" << int(type) << " candidate=" << fast << '\n';
  }
}

// One element past the allocation base. Repeated writes depend on prior
// submissions, including the last tile and partitions with multiple tiles.
void chain(const Context &ctx, DataType type) {
  constexpr size_t rows = 577, width = 1152, count = rows * width;
  Words initial(count + 2, encode(1, type)), bias(width + 2, encode(-0.5, type));
  initial.front() = initial.back() = 0xa55a;
  Buffer<uint16_t> x(ctx.stream, initial), b(ctx.stream, bias);
  auto a = x.view(ctx.device, {rows, width}, type);
  auto row = b.view(ctx.device, {width}, type);
  a.data() = static_cast<uint16_t *>(a.data()) + 1;
  row.data() = static_cast<uint16_t *>(row.data()) + 1;
  auto add = functional::prepare_add(ctx, a, row, a, {-0.5}, variant);
  auto twice = functional::prepare_add(ctx, a, a, a, {1}, variant);
  for (int i = 0; i < 4; ++i) add.run(ctx, {a, row, a});
  for (int i = 0; i < 3; ++i) twice.run(ctx, {a, a, a});
  std::fill(initial.begin() + 1, initial.end() - 1, encode(16, type));
  x.compare(initial);
  b.compare(bias);
  std::cout << "PASS dependent alias chain and offset dtype=" << int(type) << '\n';
}

void protocol(const Context &ctx) {
  const auto &reg = sdk::global_registry();
  for (auto type : {bf, fp}) {
    scaling(ctx, type);
    special(ctx, type);
    chain(ctx, type);
    for (auto layout : {Dense, Vector, Single, Expanded}) {
      Case c{9, 1024, layout, -0.5, type};
      Sample first(ctx, c, 4), second(ctx, c, 37);
      auto original = prepare(ctx, first, false);
      original.run(ctx, first.args());
      original.run(ctx, second.args());
      first.verify();
      second.verify();
      std::cout << "PASS original FP64 rebind " << int(type) << ' ' << layout << '\n';
      Sample left(ctx, c, 12), right(ctx, c, 21);
      auto p = prepare(ctx, left, true);
      require(!reg.can_prepare<C>(ctx, {left.a, left.other, left.a}, {c.alpha}),
              "default unexpectedly allows exact alias");
      require(bool(reg.can_prepare<C>(ctx, {left.a, left.other, left.a}, {c.alpha}, variant)),
              "exact left alias rejected");
      p.run(ctx, {left.a, left.other, left.a});
      if (layout == Dense) p.run(ctx, {right.a, right.other, right.other});
      else p.run(ctx, right.args());
      left.verify(1);
      right.verify(layout == Dense ? 2 : 0);
      std::cout << "PASS candidate FP64 alias/rebind " << int(type) << ' ' << layout << '\n';
    }
  }

  Sample s(ctx, {8, 1024, Vector, 1, bf}, 11);
  auto p = prepare(ctx, s, true);
  Stream second;
  Context other(ctx.device);
  other.stream = second.value;
  auto partial = s.out;
  partial.data() = static_cast<uint16_t *>(s.a.data()) + 1;
  Tensor overlap(s.out.data(), {8, 1024}, bf, ctx.device, {0, 1});
  Tensor row(s.out.data(), {1024}, bf, ctx.device);
  Tensor wrong(s.other.data(), {1023}, bf, ctx.device);
  require(!p.run_if_supported(ctx, {s.a, s.other, partial}, {}) &&
              !p.run_if_supported(ctx, {s.a, row, s.out}, {}) &&
              !p.run_if_supported(ctx, {s.a, s.other, overlap}, {}) &&
              !p.run_if_supported(ctx, {s.a, wrong, s.out}, {}) &&
              !p.run_if_supported(ctx, s.args(), {-1}) &&
              !p.run_if_supported(other, s.args(), {}) &&
              !p.run_if_supported(Context(ctx.device), s.args(), {}),
          "invalid execution accepted");
  s.x.compare(fill(s.c.n(), s.seed, bf));
  s.y.compare(fill(s.c.n(), 0, bf));
  for (double alpha : {0.1, std::numeric_limits<double>::infinity()})
    require(!reg.can_prepare<C>(ctx, s.args(), {alpha}, variant), "unsupported alpha accepted");
  Sample fallback(ctx, {3, 1023, Dense, 1, fp}, 71);
  require(!reg.can_prepare<C>(ctx, fallback.args(), {}, variant), "unsupported width accepted");
  prepare(ctx, fallback, false).run(ctx, fallback.args());
  fallback.verify();
  std::cout << "PASS overlap, alpha, shape, stream rejection and ACLNN fallback\n";
}

void measure(const Context &ctx, Case c, bool time) {
  std::cout << "CASE " << (c.dtype == bf ? "bf16" : "fp16") << ' ' << c.rows << ' '
            << c.width << ' ' << c.layout << ' ' << c.alpha << '\n';
  Sample s(ctx, c, 7);
  auto base = prepare(ctx, s, false);
  base.run(ctx, s.args());
  s.verify();
  std::cout << "PASS original FP64\n";
  Sample t(ctx, c, 7);
  auto fast = prepare(ctx, t, true);
  fast.run(ctx, t.args());
  t.verify();
  std::cout << "PASS candidate FP64\n";
  if (!time) return;
  // Same addresses, hot plans. One synchronization per batch. Alternate
  // which provider goes first and keep every wall-clock sample.
  for (int count : {1, 32}) {
    std::vector<double> samples[2];
    auto args = s.args();
    for (int pair = -8; pair < 31; ++pair) {
      for (int order = 0; order < 2; ++order) {
        int k = order ^ ((pair + 8) % 2);
        auto &plan = k ? fast : base;
        const auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < count; ++j) plan.run(ctx, args);
        check(rt::StreamSynchronize(ctx.stream), "wait for batch");
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (pair >= 0)
          samples[k].push_back(std::chrono::duration<double, std::micro>(elapsed).count() / count);
      }
    }
    for (int i : {0, 1}) {
      std::cout << "RAW_US " << count << ' ' << (i ? "candidate" : "original");
      for (auto v : samples[i]) std::cout << ' ' << v;
      std::cout << '\n';
      std::sort(samples[i].begin(), samples[i].end());
    }
    std::cout << "MEDIAN_US " << count << ' ' << samples[0][15] << ' ' << samples[1][15] << '\n';
  }
  s.verify();
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::cout << std::unitbuf;
    require(argc == 2, "pass isolated logical device index");
    auto device = select_device(std::stoi(argv[1]));
    Stream stream;
    Context ctx(device);
    ctx.stream = stream.value;
    std::cout << "ROUTES " << baseline << ' ' << variant.provider_id << '\n';
    protocol(ctx);
    for (size_t n : {7, 8, 9, 319, 320, 321})
      measure(ctx, {n, 1024, Dense, 1, bf}, false);
    for (size_t n : {1, 6, 7, 8, 279, 280, 281})
      measure(ctx, {n, 1152, Single, n == 1 ? 0. : 2., fp}, false);
    for (size_t n : {576, 577, 1025, 4096})
      for (size_t d : {1024, 1152})
        for (Layout l : {Dense, Vector, Single, Expanded})
          measure(ctx, {n, d, l, 1, bf}, true);
    for (auto type : {bf, fp})
      for (Layout l : {Dense, Single, Expanded})
        measure(ctx, {1025, 1024, l, -0.5, type}, true);
    std::cout << "PASS all residual checks\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
