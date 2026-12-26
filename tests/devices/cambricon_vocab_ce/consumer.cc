#include "../cambricon_common/device.h"
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using F = contracts::VocabCrossEntropy;
using B = contracts::VocabCrossEntropyBackward;
const Device mlu(Device::Type::kCambricon, 0);
const Policy forward{std::string("cambricon.bang.vocab_cross_entropy.vector:") + F::hash};
const Policy backward{std::string("cambricon.bang.vocab_cross_entropy_backward.vector:") + B::hash};

const Policy scalar_f{std::string("cambricon.bang.vocab_cross_entropy:") + F::hash};
const Policy scalar_b{std::string("cambricon.bang.vocab_cross_entropy_backward:") + B::hash};
const Policy ordered_f{std::string("cambricon.bang.vocab_cross_entropy.ordered:") + F::hash};
const Policy ordered_b{std::string("cambricon.bang.vocab_cross_entropy_backward.ordered:") + B::hash};

void verify_card() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2*i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "unexpected UUID");
  std::cout << "logical0 " << prop.name << " uuid=" << uuid << std::endl;
}

constexpr float guard = -9876.f;
struct Batch {
  std::size_t rows, width;
  Buffer x, labels, loss, peak, inv, dy, dx;
  std::vector<float> data, grad;
  std::vector<int64_t> ids;

  Batch(std::size_t r, std::size_t w, std::size_t shift)
      : rows(r), width(w), x((r*w+2)*4), labels((r+2)*8), loss((r+2)*4),
        peak(loss.bytes), inv(loss.bytes), dy(loss.bytes), dx(x.bytes),
        data(r*w+2, guard), grad(r+2, guard), ids(r+2, -99) {
    for (std::size_t i = 0; i < rows; ++i) {
      ids[i+1] = (i*97 + shift) % width;
      grad[i+1] = static_cast<float>(int(i % 7) - 3) / 7.f;
      for (std::size_t j = 0; j < width; ++j)
        data[i*width+j+1] = float(int((j*17 + i*29 + shift) % 223) - 111) / 16.f;
    }
  }
  void put() {
    x.put(data);
    labels.put(ids);
    dy.put(grad);
    std::vector<float> poison(rows+2, guard), matrix(rows*width+2, guard);
    loss.put(poison);
    peak.put(poison);
    inv.put(poison);
    dx.put(matrix);
  }
  Tensor matrix(Buffer &v) {
    return Tensor(static_cast<float *>(v.data)+1, {rows, width}, DataType::kFloat32, mlu);
  }
  Tensor vec(Buffer &v) {
    return Tensor(static_cast<float *>(v.data)+1, {rows}, DataType::kFloat32, mlu);
  }
  Tensor targets() {
    return Tensor(static_cast<int64_t *>(labels.data)+1, {rows}, DataType::kInt64, mlu);
  }
  F::Args f() { return {matrix(x), targets(), vec(loss), vec(peak), vec(inv)}; }
  B::Args b() { return {matrix(x), targets(), vec(peak), vec(inv), vec(dy), matrix(dx)}; }

  void verify() {
    auto l = loss.get<float>(), m = peak.get<float>(), s = inv.get<float>(), g = dx.get<float>();
    for (const auto *v : {&l, &m, &s, &g})
      require(v->front() == guard && v->back() == guard, "output overrun");
    const auto in = x.get<float>();
    require(!std::memcmp(data.data(), in.data(), x.bytes) && ids == labels.get<int64_t>() &&
            grad == dy.get<float>(), "input modified");
    double worst = 0;
    auto compare = [&](float got, double ref, const char *what, double atol = 1e-6) {
      if (std::isnan(ref)) return require(std::isnan(got), what);
      if (std::isinf(ref)) return require(got == ref, what);
      const double error = std::abs(double(got) - ref);
      worst = std::max(worst, error);
      if (!(error <= atol + 1e-6 * std::abs(ref))) {
        std::cerr << what << " got " << got << " expected " << ref << " error " << error << '\n';
        throw std::runtime_error(what);
      }
    };
    for (std::size_t i = 1; i <= rows; ++i) {
      const float *p = data.data() + (i-1)*width + 1;
      double top = -INFINITY, sum = 0;
      for (std::size_t j = 0; j < width; ++j)
        if (p[j] > top || std::isnan(p[j])) top = p[j];
      for (std::size_t j = 0; j < width; ++j) sum += std::exp(double(p[j])-top);
      const auto k = ids[i];
      const bool valid = k >= 0 && std::size_t(k) < width;
      compare(m[i], top, "row_max", 0);
      compare(s[i], 1.0/sum, "inverse_sum", 0);
      compare(l[i], valid ? (top-p[k])+std::log(sum) : NAN, "loss");
      for (std::size_t j = 0; j < width; ++j) {
        const double prob = std::exp(double(p[j])-top)/sum;
        compare(g[(i-1)*width+j+1], valid ? (prob-(int64_t(j)==k))*grad[i] : NAN, "gradient");
      }
    }
    std::cout << "verified " << rows << 'x' << width << " max_abs=" << worst << std::endl;
  }
};

void check_case(std::size_t width, const Policy &default_f, const Policy &default_b) {
  Queue first, second;
  Context ctx(mlu);
  ctx.stream = first.value;
  Batch a(13, width, 0), z(13, width, 1);
  a.ids[1] = width-1;
  a.ids[2] = -100;
  a.ids[3] = width;
  a.ids[4] = int64_t(1) << 32;
  a.ids[5] = std::numeric_limits<int64_t>::min();
  a.grad[2] = 0.f; // invalid target, even zero upstream must yield NaNs
  a.grad[6] = 0.f; // valid placeholder, ignored by the upper-layer mask
  std::fill_n(a.data.begin()+1+6*width, width, -INFINITY);
  a.data[1+7*width] = INFINITY;
  a.data[9*width] = NAN;
  std::fill_n(a.data.begin()+1+9*width, width, 1000000.f);
  if (width == 2) {
    z.data[1] = z.data[2] = 3.f;
    z.grad[1] = 2.f;
  }
  a.put();
  z.put();
  const auto &reg = sdk::global_registry();
  auto f = reg.prepare<F>(ctx, a.f(), {}, forward);
  auto b = reg.prepare<B>(ctx, a.b(), {}, backward);
  require(f.provider_id() == forward.provider_id && b.provider_id() == backward.provider_id,
          "wrong vector provider");
  require(reg.prepare<F>(ctx, a.f(), {}).provider_id() == default_f.provider_id &&
          reg.prepare<B>(ctx, a.b(), {}).provider_id() == default_b.provider_id,
          "unexpected CE default");
  Context missing(mlu);
  require(!f.run_if_supported(missing, a.f(), {}) && !b.run_if_supported(missing, a.b(), {}),
          "null queue");
  require(!f.run_if_supported(ctx, {a.matrix(a.x), a.targets(), a.vec(a.loss), a.vec(a.loss),
                                    a.vec(a.inv)}, {}), "aliased outputs");
  require(!b.run_if_supported(ctx, {a.matrix(a.x), a.targets(), a.vec(a.peak), a.vec(a.inv),
                                    a.vec(a.dy), a.matrix(a.x)}, {}), "aliased gradient");
  Buffer padded(a.x.bytes * 2);
  const Tensor strided(padded.data, {13, width}, DataType::kFloat32, mlu,
                       {static_cast<std::ptrdiff_t>(width * 2), 1});
  require(!reg.can_prepare<F>(ctx, {strided, a.targets(), a.vec(a.loss), a.vec(a.peak),
                                    a.vec(a.inv)}, {}, forward), "strided input accepted");
  require(!reg.can_prepare<B>(ctx, {a.matrix(a.x), a.targets(), a.vec(a.peak), a.vec(a.inv),
                                    a.vec(a.dy), strided}, {}, backward), "strided output accepted");
  f.run(ctx, a.f());
  b.run(ctx, a.b());
  check(cnrtQueueSync(first.value));
  ctx.stream = second.value;
  f.run(ctx, z.f());
  b.run(ctx, z.b());
  check(cnrtQueueSync(second.value));
  a.verify();
  z.verify();
}

// Reproduce valid placeholder and upstream scaling used by callers for
// ignored rows. Invalid targets passed to the raw Op are tested separately.
void check_masked_mean(bool all_ignored) {
  Queue queue;
  Context ctx(mlu);
  ctx.stream = queue.value;
  Batch a(3, 3, 1);
  const int labels[] = {all_ignored ? -100 : 1, -100, all_ignored ? -100 : 2};
  const int count = all_ignored ? 0 : 2;
  for (int i = 0; i < 3; ++i) {
    const bool keep = labels[i] != -100;
    a.ids[1+i] = keep ? labels[i] : 0;
    a.grad[1+i] = keep ? 1.f / count : 0.f;
    a.data[1+3*i] = a.data[2+3*i] = 0.f;
    a.data[3+3*i] = std::log(2.f);
  }
  a.put();
  const auto &reg = sdk::global_registry();
  reg.prepare<F>(ctx, a.f(), {}, forward).run(ctx, a.f());
  reg.prepare<B>(ctx, a.b(), {}, backward).run(ctx, a.b());
  check(cnrtQueueSync(queue.value));
  a.verify();
  const auto losses = a.loss.get<float>(), dx = a.dx.get<float>();
  float total = 0.f;
  for (int i = 0; i < 3; ++i) {
    if (labels[i] != -100) total += losses[1+i];
    else for (int j = 0; j < 3; ++j)
      require(dx[1+3*i+j] == 0.f, "ignored row gradient");
  }
  const float mean = total / static_cast<float>(count);
  require(all_ignored ? std::isnan(mean) : std::abs(mean - 1.5f*std::log(2.f)) < 1e-6f,
          "masked mean");
}

// A dominant element next to many small but collectively visible tails
// exercises the reduction independently of the usual random input.
void check_peaks() {
  Queue queue;
  Context ctx(mlu);
  ctx.stream = queue.value;
  const auto &reg = sdk::global_registry();
  constexpr int width = 151936;
  Batch a(8, width, 1);
  for (int i = 0; i < 8; ++i) {
    const int col = i == 7 ? width-1 : i*16384;
    auto row = a.data.begin()+1+i*width;
    std::fill_n(row, width, i == 7 ? -1000.f : -15.f-i);
    row[col] = i == 7 ? 1000.f : 0.f;
    a.ids[i+1] = i == 7 ? 0 : col;
    a.grad[i+1] = i % 2 ? -2.f : 2.f;
  }
  a.put();
  reg.prepare<F>(ctx, a.f(), {}, forward).run(ctx, a.f());
  reg.prepare<B>(ctx, a.b(), {}, backward).run(ctx, a.b());
  check(cnrtQueueSync(queue.value));
  a.verify();
}

void check_bindings() {
  Queue queue;
  Context ctx(mlu);
  ctx.stream = queue.value;
  const auto &reg = sdk::global_registry();
  Batch one(1, 2, 1), empty(0, 2, 1), other(1, 3, 1);
  one.data[1] = one.data[2] = 3.f;
  one.grad[1] = 2.f;
  one.put();
  auto f = reg.prepare<F>(ctx, one.f(), {}, forward);
  auto b = reg.prepare<B>(ctx, one.b(), {}, backward);
  require(!f.run_if_supported(ctx, other.f(), {}) && !b.run_if_supported(ctx, other.b(), {}),
          "prepared plan accepted new shape");
  for (auto type : {DataType::kBFloat16, DataType::kFloat16}) {
    Tensor half_x(one.x.data, {1, 2}, type, mlu), half_dx(one.dx.data, {1, 2}, type, mlu);
    require(!reg.can_prepare<F>(ctx, {half_x, one.targets(), one.vec(one.loss), one.vec(one.peak),
                                      one.vec(one.inv)}, {}, forward) &&
            !reg.can_prepare<B>(ctx, {half_x, one.targets(), one.vec(one.peak), one.vec(one.inv),
                                      one.vec(one.dy), half_dx}, {}, backward),
            "vector plan took reduced precision");
  }
  // Saved statistics must work in both directions across provider choices.
  f.run(ctx, one.f());
  reg.prepare<B>(ctx, one.b(), {}).run(ctx, one.b());
  check(cnrtQueueSync(queue.value));
  one.verify();
  one.put();
  reg.prepare<F>(ctx, one.f(), {}).run(ctx, one.f());
  b.run(ctx, one.b());
  check(cnrtQueueSync(queue.value));
  one.verify();
  empty.put();
  reg.prepare<F>(ctx, empty.f(), {}, forward).run(ctx, empty.f());
  reg.prepare<B>(ctx, empty.b(), {}, backward).run(ctx, empty.b());
  check(cnrtQueueSync(queue.value));
  empty.verify();
}

// Compare every word, including signed zero, then check the math against
// the independent FP64 reference. Re-poison outputs between executions.
void check_ordered(int rows, int width) {
  Queue first, second;
  Context ctx(mlu);
  ctx.stream = first.value;
  Batch a(rows, width, 13);
  uint32_t state = 143;
  for (int i = 1; i <= rows * width; ++i) {
    state = 1664525u * state + 1013904223u;
    a.data[i] = (int(state >> 8) - 8388608) * 0x1p-19f;
  }
  if (rows >= 8) {
    std::fill_n(a.data.begin() + 1, width, 0.f);
    a.data[1] = -0.f;
    a.ids[1] = width - 1;
    a.ids[2] = int64_t(1) << 32;
    a.ids[3] = -100;
    a.grad[3] = 0.f;
    std::fill_n(a.data.begin() + 1 + 3 * width, width, -15.f);
    a.data[4 * width] = 0.f;
    a.ids[4] = width - 1;
    a.grad[4] = 8.f / 532.f;
    a.data[1 + 4 * width] = INFINITY;
    a.data[1 + 5 * width] = NAN;
    a.data[6 * width] = -NAN;
    std::fill_n(a.data.begin() + 1 + 6 * width, width, -INFINITY);
    a.grad[8] = -0.f;
  }
  const auto &reg = sdk::global_registry();
  auto f = reg.prepare<F>(ctx, a.f(), {}, ordered_f);
  auto b = reg.prepare<B>(ctx, a.b(), {}, ordered_b);
  require(f.provider_id() == ordered_f.provider_id && b.provider_id() == ordered_b.provider_id,
          "ordered provider mismatch");
  Context missing(mlu);
  require(!f.run_if_supported(missing, a.f(), {}) && !b.run_if_supported(missing, a.b(), {}),
          "ordered null queue");
  a.put();
  reg.prepare<F>(ctx, a.f(), {}, scalar_f).run(ctx, a.f());
  reg.prepare<B>(ctx, a.b(), {}, scalar_b).run(ctx, a.b());
  check(cnrtQueueSync(first.value));
  const auto l = a.loss.get<float>(), m = a.peak.get<float>(), s = a.inv.get<float>();
  const auto g = a.dx.get<float>();
  a.put();
  ctx.stream = second.value;
  f.run(ctx, a.f());
  b.run(ctx, a.b());
  check(cnrtQueueSync(second.value));
  auto same = [](const Buffer &buf, const std::vector<float> &expected, const char *name) {
    const auto got = buf.get<float>();
    require(!std::memcmp(got.data(), expected.data(), buf.bytes), name);
  };
  same(a.loss, l, "ordered loss");
  same(a.peak, m, "ordered row_max");
  same(a.inv, s, "ordered inverse_sum");
  same(a.dx, g, "ordered gradient");
  a.verify();

  // Also exercise the SDK selection, including a scalar/ordered split.
  a.put();
  reg.prepare<F>(ctx, a.f(), {}).run(ctx, a.f());
  reg.prepare<B>(ctx, a.b(), {}).run(ctx, a.b());
  check(cnrtQueueSync(second.value));
  same(a.loss, l, "implicit loss");
  same(a.peak, m, "implicit row_max");
  same(a.inv, s, "implicit inverse_sum");
  same(a.dx, g, "implicit gradient");
}
} // namespace

int main(int argc, char **argv) {
  bool use_f = false, use_b = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--ordered-forward")) use_f = true;
    else if (!std::strcmp(argv[i], "--ordered-backward")) use_b = true;
    else throw std::runtime_error("unknown expected default");
  }
  verify_card();
  std::cout << forward.provider_id << ' ' << backward.provider_id << std::endl;
  for (auto width : {1, 2, 4, 5, 63, 64, 65, 16383, 16384, 16385, 32002, 65535, 65536, 65537, 151936, 248320})
    check_case(width, use_f ? ordered_f : scalar_f, use_b ? ordered_b : scalar_b);
  check_ordered(0, 2);
  check_ordered(1, 5);
  check_ordered(2, 32002);
  check_ordered(3, 248320);
  check_ordered(13, 65537);
  check_ordered(33, 16385);
  check_ordered(87, 151936);
  check_ordered(88, 151936);
  check_ordered(129, 16383);
  check_masked_mean(false);
  check_masked_mean(true);
  check_peaks();
  check_bindings();
}
