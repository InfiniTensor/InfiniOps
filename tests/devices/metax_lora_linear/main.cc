#include <infini/ops/contracts/lora_linear.h>
#include <infini/ops/contracts/lora_linear_backward.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using F = contracts::LoraLinear;
using B = contracts::LoraLinearBackward;
using Bits = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;

Bits encode(float v) {
  std::uint32_t u;
  std::memcpy(&u, &v, 4);
  if (std::isnan(v)) return 0x7fc0;
  return Bits((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float decode(Bits b) {
  std::uint32_t u = std::uint32_t(b) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}
float round_bf(float x) { return decode(encode(x)); }

struct Matrix {
  const std::size_t m, n, start;
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};

  Matrix(std::size_t rows, std::size_t cols, int offset)
      : m(rows), n(cols), start(8 + offset), host(rows * cols + 24, 0x5db3) {
    void *ptr;
    check(mcMalloc(&ptr, host.size() * 2));
    storage.reset(ptr);
  }
  void *ptr() const { return static_cast<Bits *>(storage.get()) + start; }
  Tensor view(Device d) const { return Tensor(ptr(), {m, n}, bf, d); }
  float get(int i, int j) const { return decode(host[start + i * n + j]); }
  void set(int i, int j, float v) { host[start + i * n + j] = encode(v); }
  void upload() {
    check(mcMemcpy(storage.get(), host.data(), host.size() * 2, mcMemcpyHostToDevice));
  }
  void verify(const char *name, bool nan = false) const {
    std::vector<Bits> got(host.size());
    check(mcMemcpy(got.data(), storage.get(), got.size() * 2, mcMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (got[i] == host[i]) continue;
      if (nan && std::isnan(decode(got[i])) && std::isnan(decode(host[i]))) continue;
      throw std::runtime_error(std::string(name) + " index " + std::to_string(i) +
                               " bits " + std::to_string(got[i]) + " vs " + std::to_string(host[i]));
    }
  }
};

struct Case {
  const int t, f, h;
  Matrix x, w, a, b, y, z, dy, dx, da, db;

  Case(int t, int f, int h, int off, bool special)
      : t(t), f(f), h(h), x(t, f, off), w(h, f, off), a(8, f, off), b(h, 8, off),
        y(t, h, off), z(t, 8, off), dy(t, h, off), dx(t, f, off), da(8, f, off), db(h, 8, off) {
    // One-hot input and gradient make the large GEMMs exact in FP32.
    for (int i = 0; i < t; ++i) {
      for (int j = 0; j < f; ++j) x.set(i, j, i == j);
      for (int j = 0; j < h; ++j) dy.set(i, j, i % h == j ? 1.0078125f : 0.f);
    }
    for (int i = 0; i < h; ++i) {
      for (int j = 0; j < f; ++j) w.set(i, j, ((i + j + off) % 9 - 4) * .25f);
      for (int r = 0; r < 8; ++r) b.set(i, r, ((i + r + off) % 7 - 3) * .125f);
    }
    for (int r = 0; r < 8; ++r)
      for (int j = 0; j < f; ++j)
        a.set(r, j, j ? ((r + j + off) % 11 - 5) * .0625f : float(r == 0));
    w.set(0, 0, -1.5f);
    b.set(0, 0, 1.0078125f);
    if (special) {
      b.set(h - 1, 0, std::numeric_limits<float>::infinity());
      b.set(h - 2, 0, -std::numeric_limits<float>::infinity());
      b.set(h - 3, 1, std::numeric_limits<float>::quiet_NaN());
    }
    for (auto *p : {&x, &w, &a, &b, &y, &z, &dy, &dx, &da, &db}) p->upload();
    check(mcDeviceSynchronize());
  }

  F::Args forward(Device d) { return {x.view(d), w.view(d), a.view(d), b.view(d), y.view(d), z.view(d)}; }
  B::Args backward(Device d, bool with_dx) {
    B::Args args{dy.view(d), x.view(d), w.view(d), a.view(d), b.view(d), z.view(d),
                 {}, da.view(d), db.view(d)};
    if (with_dx) args.dx.emplace(dx.view(d));
    return args;
  }

  void verify(float scale, bool with_dx) {
    std::vector<float> dz(t * 8);
    for (int i = 0; i < t; ++i) {
      for (int r = 0; r < 8; ++r) {
        z.set(i, r, a.get(r, i));
        float sum = 0;
        for (int j = 0; j < h; ++j) sum += round_bf(scale * dy.get(i, j)) * b.get(j, r);
        dz[8 * i + r] = round_bf(sum);
      }
      for (int j = 0; j < h; ++j) {
        float sum = 0;
        for (int r = 0; r < 8; ++r) sum += z.get(i, r) * b.get(j, r);
        y.set(i, j, w.get(j, i) + round_bf(scale * round_bf(sum)));
      }
      if (with_dx) {
        for (int j = 0; j < f; ++j) {
          float sum = 0;
          for (int r = 0; r < 8; ++r) sum += dz[8 * i + r] * a.get(r, j);
          dx.set(i, j, round_bf(dy.get(i, i % h) * w.get(i % h, j)) + round_bf(sum));
        }
      }
    }
    if (scale == 1.5f) require(y.get(0, 0) == .015625f, "rounding witness");
    for (int r = 0; r < 8; ++r) {
      for (int j = 0; j < h; ++j) {
        float sum = 0;
        for (int i = 0; i < t; ++i) sum += round_bf(scale * dy.get(i, j)) * z.get(i, r);
        db.set(j, r, sum);
      }
      for (int j = 0; j < f; ++j) {
        float sum = 0;
        for (int i = 0; i < t; ++i) sum += dz[8 * i + r] * x.get(i, j);
        da.set(r, j, sum);
      }
    }
    for (auto *p : {&x, &w, &a, &b, &dy}) p->verify("input");
    y.verify("y", true);
    z.verify("z");
    dx.verify("dx", true);
    da.verify("da", true);
    db.verify("db", true);
  }
};

void exercise(const sdk::Registry &registry, Device d, int t, int f, int h, float scale, bool dx) {
  Stream first, second;
  Context ctx(d);
  ctx.stream = first.value;
  Case p(t, f, h, 0, false), q(t, f, h, 1, !dx);
  auto a = p.forward(d);
  auto b = p.backward(d, dx);
  auto fw = registry.prepare<F>(ctx, a, {scale});
  auto bw = registry.prepare<B>(ctx, b, {scale});
  const auto bytes = bw.workspace_size_in_bytes();
  require(!fw.workspace_size_in_bytes() && bytes == 16u * t,
          "workspace size");
  Matrix scratch(1, bytes / 2, 0);
  ctx.workspace = scratch.ptr();
  ctx.workspace_size_in_bytes = bytes - 1;
  require(!bw.run_if_supported(ctx, b, {scale}), "short workspace");
  ctx.workspace_size_in_bytes = bytes;
  const auto reject_forward = [&](Tensor x, Tensor y) {
    require(!fw.run_if_supported(ctx, {x, a.w, a.a, a.b0, y, a.z}, {scale}), "invalid forward");
  };
  reject_forward(a.x, Tensor(p.z.ptr(), a.y.shape(), bf, d));
  reject_forward(a.x, Tensor(nullptr, a.y.shape(), bf, d));
  reject_forward(Tensor(nullptr, a.x.shape(), bf, d), a.y);
  const auto reject_backward = [&](Tensor da, Tensor db) {
    require(!bw.run_if_supported(ctx, {b.dy, b.x, b.w, b.a, b.b0, b.z, b.dx, da, db}, {scale}),
            "invalid backward");
  };
  reject_backward(b.da, Tensor(p.da.ptr(), b.db0.shape(), bf, d));
  reject_backward(a.a, b.db0);
  reject_backward(Tensor(nullptr, b.da.shape(), bf, d), b.db0);
  require(!registry.can_prepare<F>(ctx, a, {std::numeric_limits<float>::infinity()}), "infinite scale");
  require(!registry.can_prepare<B>(ctx, b, {std::numeric_limits<float>::quiet_NaN()}), "NaN scale");
  require(!fw.run_if_supported(ctx, a, {scale + 1.f}), "rebound scale");
  require(!bw.run_if_supported(ctx, p.backward(d, !dx), {scale}), "rebound optional output");
  for (std::size_t rank : {0, 7, 16}) {
    const Tensor left(nullptr, {rank, p.a.n}, bf, d), right(nullptr, {p.b.m, rank}, bf, d);
    const Tensor saved(nullptr, {p.x.m, rank}, bf, d);
    require(!registry.can_prepare<F>(ctx, {a.x, a.w, left, right, a.y, saved}, {scale}),
            "unsupported forward rank");
    require(!registry.can_prepare<B>(ctx, {b.dy, b.x, b.w, left, right, saved, b.dx, left, right}, {scale}),
            "unsupported backward rank");
  }
  const Tensor empty(nullptr, {0, p.x.n}, bf, d);
  require(!registry.can_prepare<F>(ctx, {empty, a.w, a.a, a.b0, a.y, a.z}, {scale}), "empty batch");
  const Tensor padded(nullptr, {p.x.m, p.x.n}, bf, d, {f + 1, 1});
  require(!registry.can_prepare<F>(ctx, {padded, a.w, a.a, a.b0, a.y, a.z}, {scale}),
          "padded matrix");
  const Tensor half(nullptr, a.x.shape(), DataType::kFloat16, d);
  require(!registry.can_prepare<F>(ctx, {half, a.w, a.a, a.b0, a.y, a.z}, {scale}), "wrong dtype");
  auto wrong = ctx;
  wrong.workspace = p.x.ptr();
  bool rejected = false;
  try { bw.run(wrong, b); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "workspace alias");
  wrong = ctx;
  const auto reject = [&] {
    require(!fw.run_if_supported(wrong, a, {scale}) && !bw.run_if_supported(wrong, b, {scale}),
            "invalid stream");
  };
  wrong.stream = nullptr;
  reject();
  mcCtx_t owner{}, alternate{};
  check(mcCtxGetCurrent(&owner));
  check(mcCtxCreate(&alternate, 0, 0));
  {
    Stream foreign;
    wrong.stream = foreign.value;
    check(mcCtxSetCurrent(owner));
    reject();
    check(mcCtxSetCurrent(alternate));
    reject();
  }
  check(mcCtxDestroy(alternate));
  check(mcCtxSetCurrent(owner));
  check(mcDeviceSynchronize());
  for (auto *m : {&p.y, &p.z, &p.da, &p.db, &p.dx}) m->verify("reject wrote output");
  for (auto *test : {&p, &q}) {
    ctx.stream = test == &p ? first.value : second.value;
    fw.run(ctx, test->forward(d));
    bw.run(ctx, test->backward(d, dx));
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    test->verify(scale, dx);
  }
  std::cout << "PASS " << fw.provider_id() << " " << bw.provider_id()
            << " T=" << t << " F=" << f << " H=" << h << " scale=" << scale
            << " dx=" << dx << " bytes=" << bytes << std::endl;
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  check(mcSetDevice(0));
  const Device d(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(d.type());
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  exercise(registry, d, 65, 512, 513, 1.5f, true);
  exercise(registry, d, 67, 512, 513, -0.75f, false);
  exercise(registry, d, 316, 10240, 2560, 2.f, true);
  exercise(registry, d, 257, 8192, 128, 2.f, true);
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
