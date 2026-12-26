#include <infini/ops/contracts/convolution_backward.h>
#include "../ascend_common/device_fixture.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Op = contracts::ConvolutionBackward;
using Floats = std::vector<float>;

constexpr size_t side = 448, patch = 14, grid = side / patch;
constexpr size_t channels = 1024, positions = grid * grid, taps = 3 * patch * patch;
constexpr size_t count = positions * taps;
static_assert(count == channels * taps); // X and W may share a read-only allocation.
constexpr float guard = -123456;
const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, false};
const Policy policy{std::string("ascend.aclnn.conv2d_backward:") + Op::hash};

size_t pixel(size_t p, size_t f) {
  return ((f / (patch * patch) * side + p / grid * patch + f / patch % patch) * side
          + p % grid * patch + f % patch);
}

// Separable integer data makes every term and partial sum exactly representable.
// Verify all entries in linear time, independently of vendor reduction grouping.
struct Case {
  size_t off;
  Floats x, w, dy, dx, dw, db;

  Case(int mask, size_t seed, bool poison)
      : off(seed), x(count + 16, guard), w(x), dy(channels * positions + 16, guard),
        dx(x), dw(x), db(channels + 16, guard) {
    auto g = [=](size_t c) { return int((c * 7 + seed) % 13) - 5; };
    auto q = [=](size_t p) { return int((p * 3 + seed) % 11) - 4; };
    auto u = [](size_t c) { return int(c % 5) - 1; };
    auto v = [](size_t p) { return int(p % 7) - 2; };
    int sum_g = 0, sum_q = 0, sum_qv = 0;
    for (size_t c = 0; c < channels; ++c) sum_g += g(c) * u(c);
    for (size_t p = 0; p < positions; ++p) sum_q += q(p);
    for (size_t p = 0; p < positions; ++p) sum_qv += q(p) * v(p);
    for (size_t c = 0; c < channels; ++c) {
      for (size_t p = 0; p < positions; ++p)
        dy[off + c * positions + p] = g(c) * q(p);
      if (mask & 4) db[off + c] = g(c) * sum_q;
    }
    for (size_t f = 0; f < taps; ++f) {
      const int a = int((f + seed) % 17) - 8, b = int((f + seed) % 19) - 9;
      for (size_t p = 0; p < positions; ++p) {
        const auto i = off + pixel(p, f);
        x[i] = a * v(p);
        if (mask & 1) dx[i] = b * q(p) * sum_g;
      }
      for (size_t c = 0; c < channels; ++c) {
        const auto i = off + c * taps + f;
        w[i] = b * u(c);
        if (mask & 2) dw[i] = a * g(c) * sum_qv;
      }
    }
    if (poison) {
      if (!(mask & 1)) w[off] = std::numeric_limits<float>::quiet_NaN();
      if (!(mask & 2)) x[off] = std::numeric_limits<float>::infinity();
      if (mask == 4) {
        dy[off] = db[off] = std::numeric_limits<float>::quiet_NaN();
        dy[off + positions] = db[off + 1] = -std::numeric_limits<float>::infinity();
        dy[off + 2 * positions] = db[off + 2] = std::numeric_limits<float>::infinity();
      }
    }
  }
};

struct Bindings {
  Case ref;
  Buffer<float> x, w, dy, dx, dw, db;
  Op::Args args;

  Bindings(const Context &ctx, rt::Stream stream, int mask, bool reuse)
      : ref(mask, reuse ? 1 : 8, !reuse),
        x(stream, ref.x), w(stream, ref.w), dy(stream, ref.dy),
        dx(stream, Floats(ref.dx.size(), guard)), dw(stream, Floats(ref.dw.size(), guard)),
        db(stream, Floats(ref.db.size(), guard)),
        args{view(ctx, dy, {1, channels, grid, grid}),
             view(ctx, reuse && !(mask & 2) ? w : x, {1, 3, side, side}),
             view(ctx, reuse && (mask & 2) && !(mask & 1) ? x : w, {channels, 3, patch, patch}),
             {}, {}, {}} {
    if (mask & 1) args.grad_input.emplace(view(ctx, dx, {1, 3, side, side}));
    if (mask & 2) args.grad_weight.emplace(view(ctx, dw, {channels, 3, patch, patch}));
    if (mask & 4) args.grad_bias.emplace(view(ctx, db, {channels}));
  }

  Tensor view(const Context &ctx, const Buffer<float> &buffer, Tensor::Shape shape) const {
    auto base = buffer.view(ctx.device, shape, DataType::kFloat32);
    return Tensor(static_cast<float *>(base.data()) + ref.off, shape, DataType::kFloat32, ctx.device);
  }

  void verify() const {
    auto unchanged = [](const Buffer<float> &buffer, const Floats &expected) {
      const auto actual = buffer.read();
      require(!std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)),
              "input or guard overwritten");
    };
    unchanged(x, ref.x);
    unchanged(w, ref.w);
    unchanged(dy, ref.dy);
    dx.compare(ref.dx);
    dw.compare(ref.dw);
    const auto bias = db.read();
    for (size_t i = 0; i < bias.size(); ++i)
      require(bias[i] == ref.db[i] || (std::isnan(ref.db[i]) && std::isnan(bias[i])),
              "bias or guard mismatch");
  }
};

void negative(sdk::Plan<Op> &plan, Context ctx, const Op::Args &a) {
  auto reject = [&](const Op::Args &bad) {
    try {
      plan.run(ctx, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid convolution backward rebind accepted");
  };
  auto bad = a;
  bad.grad_weight.emplace(a.weight);
  reject(bad);
  bad.grad_weight.emplace(*a.grad_weight);
  auto *ptr = static_cast<float *>(bad.grad_weight->data());
  auto *bias_ptr = static_cast<char *>(bad.grad_bias->data());
  bad.grad_bias.emplace(ptr + 1, Tensor::Shape{channels}, DataType::kFloat32, ctx.device);
  reject(bad);
  bad.grad_bias.emplace(bias_ptr + 1, Tensor::Shape{channels},
                        DataType::kFloat32, ctx.device);
  reject(bad);
  bad.grad_bias.reset();
  reject(bad);
  ctx.stream = nullptr;
  reject(a);
}
} // namespace

int main() {
  Context first(select_device(0)), second(first);
  Stream s, t;
  first.stream = s.value;
  second.stream = t.value;
  for (int mask = 0; mask < 8; ++mask) {
    Bindings a(first, s.value, mask, false), b(second, t.value, mask, true);
    auto plan = sdk::global_registry().prepare<Op>(first, a.args, attrs, policy);
    if (mask == 7) negative(plan, first, a.args);
    plan.run(first, a.args);
    check(rt::StreamSynchronize(s.value), "finish first stream");
    a.verify();
    plan.run(second, b.args);
    check(rt::StreamSynchronize(t.value), "finish second stream");
    b.verify();
    a.verify();
    std::cout << "patch backward mask " << mask << " passed\n";
  }
}
