#include <infini/ops/contracts/convolution_backward.h>
#include "tests/devices/cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::ConvolutionBackward;
using V = std::vector<float>;
constexpr auto fp = DataType::kFloat32;
constexpr float guard = -993.f;
const Policy policy{"hygon.dtk.patch_backward_blas"};
const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1};

float *ptr(const Buffer &b, int offset = 4) {
  return static_cast<float *>(b.data.get()) + offset;
}

// Integer multiples of 1/8 with products bounded by 1 give exact FP32
// sums in any order. Isolate a low mantissa bit on a separate channel.
struct Data {
  std::size_t n, c, p;
  V x, dy, w, dw, db;
  Data(size_t grid, size_t channels, int seed)
      : n(grid), c(channels), p(n * n), x(588 * p + 8, guard), dy(c * p + 8, guard),
        w(c * 588 + 8, guard), dw(w.size(), guard), db(c + 8, guard) {
    std::mt19937 rng(seed);
    for (auto *v : {&x, &dy, &w})
      for (size_t i = 4; i + 4 < v->size(); ++i)
        (*v)[i] = (int(rng() % 17) - 8) / 8.f;
    std::fill_n(dy.begin() + 4, p, 0.f);
    for (size_t i = 0; i < c; ++i) dy[4 + i * p] = 0.f;
    dy[4] = 1.f;
    x[4] = std::nextafter(1.f, 2.f);
  }

  // Independent CPU correlation. Reuse each spatial gradient across taps.
  void reference() {
    std::fill_n(dw.begin() + 4, c * 588, 0.f);
    std::fill_n(db.begin() + 4, c, 0.f);
    for (size_t o = 0; o < c; ++o)
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
          const float g = dy[4 + o * p + i * n + j];
          db[4 + o] += g;
          for (size_t d = 0; d < 3; ++d)
            for (size_t u = 0; u < 14; ++u) {
              const size_t row = (d * n + i) * 14 + u;
              for (size_t v = 0; v < 14; ++v)
                dw[4 + ((o * 3 + d) * 14 + u) * 14 + v] +=
                    g * x[4 + row * n * 14 + j * 14 + v];
            }
        }
  }
};

struct Binding {
  const Data &d;
  Buffer x, dy, w, dw, db, scratch;
  explicit Binding(const Data &d)
      : d(d), x(d.x), dy(d.dy), w(d.w), dw(V(d.dw.size(), guard)),
        db(V(d.db.size(), guard)), scratch(V(d.x.size(), guard)) {}
  Op::Args args(Device dev, int offset = 4) const {
    return {Tensor(ptr(dy), {1, d.c, d.n, d.n}, fp, dev),
            Tensor(ptr(x, offset), {1, 3, d.n * 14, d.n * 14}, fp, dev),
            Tensor(ptr(w), {d.c, 3, 14, 14}, fp, dev), std::nullopt,
            Tensor(ptr(dw), {d.c, 3, 14, 14}, fp, dev), Tensor(ptr(db), {d.c}, fp, dev)};
  }
  void workspace(Context &ctx) const {
    ctx.workspace = ptr(scratch);
    ctx.workspace_size_in_bytes = (d.x.size() - 8) * sizeof(float);
  }
  void verify() const {
    require(x.read() == d.x && dy.read() == d.dy && w.read() == d.w, "input or guard");
    require(dw.read() == d.dw && db.read() == d.db, "incorrect dW/db or guards");
    auto temp = scratch.read();
    for (int i = 0; i < 4; ++i)
      require(temp[i] == guard && temp[temp.size() - 1 - i] == guard, "workspace guard");
  }
};

void check(Context ctx, Context alt, size_t n, size_t c) {
  const auto &r = sdk::global_registry();
  const auto dev = ctx.device;
  Data d(n, c, 31), e(n, c, 97);
  Binding a(d), b(e);
  auto args = a.args(dev);
  auto base = r.prepare<Op>(ctx, args, attrs);
  require(base.provider_id() == "hygon.miopen.convolution_backward", "default changed");
  require(!r.can_replace<Op>(ctx, args, attrs, policy), "alignment must constrain retained plans");
  auto plan = r.prepare<Op>(ctx, args, attrs, policy);
  a.workspace(ctx);
  b.workspace(alt);
  require(plan.provider_id() == policy.provider_id &&
              plan.workspace_size_in_bytes() == ctx.workspace_size_in_bytes, "variant selection");
  auto reject = [&](const Context &bad, const Op::Args &v, const Op::Attrs &options) {
    require(!r.can_prepare<Op>(bad, v, options, policy), "eligibility");
    require(!plan.run_if_supported(bad, v, options), "submitted invalid binding");
  };
  auto missing = ctx;
  missing.stream = nullptr;
  reject(missing, args, attrs);
  auto deterministic = attrs;
  deterministic.deterministic = true;
  reject(ctx, args, deterministic);
  reject(ctx, a.args(dev, 5), attrs);
  reject(ctx, {args.grad_out, args.input, args.weight, {}, args.grad_weight, {}}, attrs);
  reject(ctx, {args.grad_out, args.input, args.weight, {}, args.grad_weight,
               Tensor(ptr(a.dw), {c}, fp, dev)}, attrs);
  reject(ctx, {args.grad_out, args.input, args.weight, {},
               Tensor(ptr(a.w), {c, 3, 14, 14}, fp, dev), args.grad_bias}, attrs);
  reject(ctx, {args.grad_out, Tensor(ptr(a.x), {1, 3, n * 14, n * 14}, fp, dev,
                                     {0, 1, int64_t(n * 42), 3}),
               args.weight, {}, args.grad_weight, args.grad_bias}, attrs);
  for (int k = 0; k < 3; ++k) {
    auto bad = ctx;
    if (k == 0) --bad.workspace_size_in_bytes;
    if (k == 1) bad.workspace = ptr(a.scratch, 5);
    if (k == 2) bad.workspace = ptr(a.x);
    bool refused = false;
    try { plan.run(bad, args); } catch (const std::invalid_argument &) { refused = true; }
    require(refused, "bad workspace accepted");
  }
  require(a.dw.read() == d.dw && a.db.read() == d.db, "rejected call wrote output");
  d.reference();
  e.reference();
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  a.verify();
  plan.run(alt, b.args(dev));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(alt.stream)));
  b.verify();
  a.verify();
  std::cout << "PASS " << n * 14 << " c=" << c << " outputs=" << c * 589
            << " bindings=2 ws=" << plan.workspace_size_in_bytes() << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "one visible device required");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(argc == 2 && !strcasecmp(bus, argv[1]), "expected physical PCI address");
    checked(cudaSetDevice(0));
    Stream first, second;
    Context ctx(Device(Device::Type::kHygon, 0)), alt(ctx.device);
    ctx.stream = first.handle;
    alt.stream = second.handle;
    check(ctx, alt, 24, 1024);
    check(ctx, alt, 32, 1024);
    check(ctx, alt, 64, 1152);
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
  return 0;
}
