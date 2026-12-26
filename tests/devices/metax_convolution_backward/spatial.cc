#include <infini/ops/contracts/convolution_backward.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <random>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::ConvolutionBackward;
constexpr float guard = -99173.f;

struct Shape {
  size_t n, ci, co, h, stride;
  size_t side() const { return (h - 1) / stride + 1; }
};

struct Array {
  static std::vector<float> values(size_t count, int seed) {
    std::vector<float> v(count + 8, guard);
    std::mt19937 rng(seed);
    for (size_t i = 1; i <= count; ++i)
      v[i] = seed < 0 ? guard : seed == 0 ? 1.f : int(rng() % 257) / 128.f - 1.f;
    return v;
  }
  std::vector<float> host;
  Buffer buf;
  Array(size_t count, int seed) : host(values(count, seed)), buf(host) {}
  Tensor view(const Context &ctx, Tensor::Shape shape) const {
    return Tensor(static_cast<float *>(buf.storage.get()) + 1, shape, DataType::kFloat32, ctx.device);
  }
  void check_guard() const {
    auto v = buf.read();
    require(v.front() == guard, "underrun");
    for (size_t i = v.size() - 7; i < v.size(); ++i) require(v[i] == guard, "overrun");
  }
};

struct Case {
  Shape s;
  Array x, w, dy, dx, dw;
  Case(Shape a, int seed)
      : s(a), x(s.n*s.ci*s.h*s.h, seed), w(s.co*s.ci*9, seed ? seed+1 : 0),
        dy(s.n*s.co*s.side()*s.side(), seed ? seed+2 : 0),
        dx(x.host.size()-8, -1), dw(w.host.size()-8, -1) {}
  Op::Args args(const Context &ctx, int mask) const {
    Tensor::Shape in{s.n,s.ci,s.h,s.h}, filter{s.co,s.ci,3,3};
    Op::Args a{dy.view(ctx, {s.n,s.co,s.side(),s.side()}), x.view(ctx,in), w.view(ctx,filter), {}, {}, {}};
    if (mask & 1) a.grad_input.emplace(dx.view(ctx,in));
    if (mask & 2) a.grad_weight.emplace(dw.view(ctx,filter));
    return a;
  }
  void verify(int mask) const {
    require(x.buf.matches(x.host) && w.buf.matches(w.host) && dy.buf.matches(dy.host), "input changed");
    dx.check_guard();
    dw.check_guard();
    if (!(mask & 1)) require(dx.buf.matches(dx.host), "masked dX changed");
    if (!(mask & 2)) require(dw.buf.matches(dw.host), "masked dW changed");
  }
  // Count valid pairs along each axis independently for unit operands.
  void ones(int mask) const {
    std::vector<size_t> pixels(s.h), taps(3);
    for (size_t o = 0; o < s.side(); ++o)
      for (size_t k = 0; k < 3; ++k) {
        const size_t p = o*s.stride + k;
        if (p > 0 && p <= s.h) {
          ++pixels[p-1];
          ++taps[k];
        }
      }
    auto check_all = [](const Array &a, size_t count, const auto &axis) {
      auto v = a.buf.read();
      for (size_t i = 0; i < v.size()-8; ++i)
        require(v[i+1] == float(count * axis[i % axis.size()] * axis[i / axis.size() % axis.size()]),
                "spatial gradient mismatch");
    };
    if (mask & 1) check_all(dx, s.co, pixels);
    if (mask & 2) check_all(dw, s.n, taps);
  }
};

void verify(const sdk::Registry &local, Context ctx, Shape s, int mask, bool deterministic) {
  Case a(s, 0), b(s, 73), ref(s, 73);
  const auto first = a.args(ctx, mask), second = b.args(ctx, mask), expected = ref.args(ctx, mask);
  int64_t step = s.stride;
  const Op::Attrs attrs{{step, step}, {1, 1}, {1, 1}, 1, deterministic};
  auto plan = local.prepare<Op>(ctx, first, attrs);
  auto base = sdk::global_registry().prepare<Op>(ctx, expected, attrs);
  require(plan.provider_id() == "metax.mcdnn.convolution_backward" && !plan.capture_safe(),
          "unexpected provider or capture policy");
  auto bytes = std::max(plan.workspace_size_in_bytes(), base.workspace_size_in_bytes());
  Buffer scratch(std::vector<float>(bytes / sizeof(float) + 1));
  ctx.workspace = scratch.storage.get();
  ctx.workspace_size_in_bytes = bytes;
  auto reject = [&](const Context &context, const Op::Args &args) {
    try {
      plan.run(context, args);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid binding accepted");
  };
  Stream other;
  auto changed = ctx;
  changed.stream = other.value;
  reject(changed, first);
  auto alias = first;
  if (mask & 1) alias.grad_input.emplace(first.input);
  else alias.grad_weight.emplace(first.weight);
  reject(ctx, alias);
  if (mask == 3) {
    auto overlap = first;
    const auto &larger = a.dx.buf.bytes >= a.dw.buf.bytes ? a.dx : a.dw;
    overlap.grad_input.emplace(larger.view(ctx, Tensor::Shape(first.input.shape())));
    overlap.grad_weight.emplace(larger.view(ctx, Tensor::Shape(first.weight.shape())));
    reject(ctx, overlap);
  }

  auto sync = [&] { check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream))); };
  plan.run(ctx, first);
  sync();
  a.verify(mask);
  a.ones(mask);
  plan.run(ctx, second);
  sync();
  base.run(ctx, expected);
  sync();
  b.verify(mask);
  ref.verify(mask);
  require(b.dx.buf.matches(ref.dx.buf.read()) && b.dw.buf.matches(ref.dw.buf.read()), "rebind mismatch");
  if (deterministic) {
    auto extrema = [](Array &v) {
      v.host[1] = std::numeric_limits<float>::quiet_NaN();
      v.host[2] = -std::numeric_limits<float>::infinity();
      v.host[3] = -0.f;
      v.host[v.host.size()-8] = std::numeric_limits<float>::denorm_min();
      check(mcMemcpy(v.buf.storage.get(), v.host.data(), v.buf.bytes, mcMemcpyHostToDevice));
    };
    for (auto *p : {&b, &ref}) {
      extrema(p->x);
      extrema(p->w);
      extrema(p->dy);
    }
    base.run(ctx, expected);
    sync();
    for (int rep = 0; rep < 2; ++rep) {
      plan.run(ctx, second);
      sync();
      b.verify(mask);
      require(b.dx.buf.matches(ref.dx.buf.read()) && b.dw.buf.matches(ref.dw.buf.read()), "special values");
    }
  }
  std::cout << "PASS " << s.n << ' ' << s.ci << ' ' << s.co << ' ' << s.h << ' '
            << s.stride << ' ' << mask << ' ' << deterministic << '\n';
}
} // namespace

int main() {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "isolate one MACA device");
    Device device(Device::Type::kMetax, 0);
    infini::rt::set_runtime_device_type(device.type());
    check(mcSetDevice(0));
    Stream stream;
    Context ctx(device);
    ctx.stream = stream.value;
    sdk::Registry local;
    sdk::register_local_providers(local);
    local.freeze();
    for (int mask : {1, 2, 3}) {
      verify(local, ctx, {32, 512, 512, 4, 1}, mask, false);
      verify(local, ctx, {32, 256, 512, 8, 2}, mask, false);
      verify(local, ctx, {2, 5, 7, 9, 2}, mask, true);
    }
    local.clear_plan_cache();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
