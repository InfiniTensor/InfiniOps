// Standalone test against a co-installed native DTK and linked ATen SDK.
#include "tests/devices/cuda_eager_fixture.h"
#include <cuda_fp16.h>
#include <infini/ops/contracts/layer_norm_training.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::LayerNormTraining;
using Words = std::vector<float>;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32, half_type = DataType::kFloat16;
const Policy candidate{std::string("hygon.aten.layer_norm_training:") + Op::hash};
const std::string original = std::string("hygon.dtk.layer_norm_training:") + Op::hash;
const Op::Attrs attrs{1.e-6};

struct Field {
  DataType type;
  size_t size, step, start;
  Words host;
  Buffer gpu;

  Field(DataType t, size_t n, bool shifted)
      : type(t), size(n), step(t == fp ? 4 : 2), start(16 + shifted * step),
        host((n * step + 3) / 4 + 12, -9.f), gpu(host) {}

  void *data() { return static_cast<char *>(gpu.data.get()) + start; }

  // Inputs are exact dyadic fractions representable in all three types.
  void set(size_t i, float value) {
    auto dst = reinterpret_cast<char *>(host.data()) + start + step * i;
    if (type == fp) std::memcpy(dst, &value, 4);
    else if (type == bf) std::memcpy(dst, reinterpret_cast<char *>(&value) + 2, 2);
    else {
      auto h = __float2half(value);
      std::memcpy(dst, &h, 2);
    }
  }
  float get(const Words &values, size_t i) const {
    const auto src = reinterpret_cast<const char *>(values.data()) + start + step * i;
    if (type == half_type) {
      __half h;
      std::memcpy(&h, src, 2);
      return __half2float(h);
    }
    float v = 0;
    std::memcpy(reinterpret_cast<char *>(&v) + 4 - step, src, step);
    return v;
  }
  void unchanged() const {
    require(!std::memcmp(gpu.read().data(), host.data(), gpu.bytes()), "input modified");
  }
  Words read() const {
    const auto values = gpu.read();
    auto end = start + size * step;
    require(!std::memcmp(values.data(), host.data(), start) &&
            !std::memcmp(reinterpret_cast<const char *>(values.data()) + end,
                         reinterpret_cast<const char *>(host.data()) + end, gpu.bytes() - end),
            "guard overwritten");
    return values;
  }
};

struct Batch {
  size_t rows, cols;
  DataType type;
  Field x, w, b, y, m, r;
  Batch(size_t rows, size_t cols, DataType type, bool shifted)
      : rows(rows), cols(cols), type(type), x(type, rows * cols, shifted),
        w(type, cols, shifted), b(type, cols, shifted), y(type, rows * cols, shifted),
        m(fp, rows, shifted), r(fp, rows, shifted) {
    std::mt19937 rng(173 + shifted);
    for (size_t i = 0; i < cols; ++i) {
      w.set(i, (int(rng() % 81) - 40) / 32.f);
      b.set(i, (int(rng() % 65) - 32) / 64.f);
    }
    for (size_t i = 0; i < rows * cols; ++i)
      x.set(i, i < cols ? 1.25f : (int(rng() % 255) - 127) / 32.f);
    for (auto p : {&x, &w, &b}) p->gpu.reset(p->host);
    checked(cudaStreamSynchronize(nullptr));
  }
  Op::Args args(Device dev, int mask, bool rank3) {
    std::vector<size_t> shape{rows, cols}, stats{rows, 1};
    if (rank3) {
      shape.insert(shape.begin(), 1);
      stats.insert(stats.begin(), 1);
    }
    Op::Args a{Tensor(x.data(), shape, type, dev), {}, {}, Tensor(y.data(), shape, type, dev),
               Tensor(m.data(), stats, fp, dev), Tensor(r.data(), stats, fp, dev)};
    if (mask & 1) a.weight.emplace(Tensor(w.data(), {cols}, type, dev));
    if (mask & 2) a.bias.emplace(Tensor(b.data(), {cols}, type, dev));
    return a;
  }
  void verify(int mask, const std::string &id) {
    for (auto p : {&x, &w, &b}) p->unchanged();
    const auto out = y.read(), means = m.read(), inv = r.read();
    double max_y = 0, max_m = 0, max_r = 0;
    auto check = [](double actual, double expected, double tol, double &maximum) {
      double diff = std::abs(actual - expected);
      maximum = std::max(diff, maximum);
      if (!(diff <= tol)) {
        std::cerr << "actual=" << actual << " expected=" << expected << " tolerance=" << tol << '\n';
        throw std::runtime_error("reference mismatch");
      }
    };
    for (size_t i = 0; i < rows; ++i) {
      double mean = 0, square = 0;
      for (size_t j = 0; j < cols; ++j) {
        double v = x.get(x.host, i * cols + j);
        mean += v;
        square += v * v;
      }
      mean /= cols;
      double rs = 1. / std::sqrt(square / cols - mean * mean + attrs.eps);
      check(m.get(means, i), mean, 2e-5, max_m);
      check(r.get(inv, i), rs, 2e-5 + 2e-6 * rs, max_r);
      for (size_t j = 0; j < cols; ++j) {
        const auto k = i * cols + j;
        double ref = (x.get(x.host, k) - mean) * rs;
        if (mask & 1) ref *= w.get(w.host, j);
        if (mask & 2) ref += b.get(b.host, j);
        double tol = 2e-5 + std::abs(ref) * (type == bf ? 0.00391 : type == fp ? 2e-6 : 0.00049);
        check(y.get(out, k), ref, tol, max_y);
      }
    }
    std::cout << "PASS " << id << " rows=" << rows << " cols=" << cols << " dtype=" << int(type)
              << " mask=" << mask << " offset=" << x.start << " max_abs(y,mean,rstd)="
              << max_y << "," << max_m << "," << max_r << std::endl;
  }
};

void sync(const Context &ctx) {
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
}

void accuracy(Context ctx, void *other, size_t rows, size_t cols, DataType t, int mask, bool rank3) {
  auto &reg = sdk::global_registry();
  Batch first(rows, cols, t, false), second(rows, cols, t, true);
  auto a = first.args(ctx.device, mask, rank3);
  auto native = reg.prepare<Op>(ctx, a, attrs);
  require(native.provider_id() == original, "native default changed");
  native.run(ctx, a);
  sync(ctx);
  first.verify(mask, native.provider_id());
  auto plan = reg.prepare<Op>(ctx, a, attrs, candidate);
  require(plan.provider_id() == candidate.provider_id && !plan.capture_safe(), "candidate ID or capture");
  auto stream = ctx.stream;
  for (auto p : {&first, &second, &first}) {
    ctx.stream = p == &second ? other : stream;
    p->y.gpu.reset(p->y.host);
    p->m.gpu.reset(p->m.host);
    p->r.gpu.reset(p->r.host);
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, p->args(ctx.device, mask, rank3));
    sync(ctx);
    p->verify(mask, plan.provider_id());
  }
}

void negative(Context ctx) {
  auto &reg = sdk::global_registry();
  Batch batch(2, 8, fp, false);
  auto a = batch.args(ctx.device, 3, false);
  auto plan = reg.prepare<Op>(ctx, a, attrs, candidate);
  auto binding = [&](Tensor in, Tensor out, Tensor mean) {
    return Op::Args{in, a.weight, a.bias, out, mean, a.rstd};
  };
  require(!plan.run_if_supported(ctx, binding(a.input, a.input, a.mean), attrs), "input alias");
  require(!plan.run_if_supported(ctx, binding(a.input, a.out, a.rstd), attrs), "stats alias");
  Tensor overlap(static_cast<char *>(batch.x.data()) + 4, {2, 8}, fp, ctx.device);
  require(!plan.run_if_supported(ctx, binding(a.input, overlap, a.mean), attrs), "partial alias");
  Tensor padded(batch.x.data(), {2, 8}, fp, ctx.device, {9, 1});
  require(!Op::validate(ctx, binding(padded, a.out, a.mean), attrs, true), "padded input accepted");
  require(!Op::validate(ctx, a, {-1.}, true), "negative epsilon accepted");
  Context no_stream(ctx.device);
  require(!plan.run_if_supported(no_stream, a, attrs), "missing stream");
  for (auto p : {&batch.x, &batch.w, &batch.b, &batch.y, &batch.m, &batch.r}) p->unchanged();

  const auto pref = reg.resolve_preference<Op>(ctx, candidate);
  auto select = [&](const auto &) { return &pref; };
  require(reg.prepare_preferred<Op>(ctx, a, attrs, select).provider_id() == candidate.provider_id,
          "preference ignored");
  Batch wide(2, 65536, bf, false);
  auto wide_args = wide.args(ctx.device, 3, false);
  auto fallback = reg.prepare_preferred<Op>(ctx, wide_args, attrs, select);
  require(fallback.provider_id() == original, "pre-submit fallback");
  fallback.run(ctx, wide_args);
  sync(ctx);
  wide.verify(3, original);
  std::cout << "PASS layout, aliases, eps, missing stream, preference and fallback" << std::endl;
}

void bench(Context ctx, size_t rows, size_t cols) {
  Batch batch(rows, cols, bf, false);
  auto a = batch.args(ctx.device, 3, true);
  auto &reg = sdk::global_registry();
  auto base = reg.prepare<Op>(ctx, a, attrs);
  auto aten = reg.prepare<Op>(ctx, a, attrs, candidate);
  require(base.provider_id() == original && aten.provider_id() == candidate.provider_id, "bench IDs");
  for (int i = -6; i < 30; ++i) {
    for (int j = 0; j < 2; ++j) {
      auto &plan = ((i + j) % 2) ? base : aten;
      auto start = std::chrono::steady_clock::now();
      plan.run(ctx, a);
      sync(ctx);
      auto elapsed = std::chrono::steady_clock::now() - start;
      if (i >= 0)
        std::cout << "TIME " << rows << " " << cols << " " << i << " " << plan.provider_id()
                  << " " << std::chrono::duration<double, std::micro>(elapsed).count() << "\n";
    }
  }
}
} // namespace

int main(int argc, char **argv) try {
  int count;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose only one Hygon device");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  std::cout << "streams " << ctx.stream << " " << second.handle << std::endl;
  const std::string mode = argc > 1 ? argv[1] : "test";
  if (mode == "bench") {
    bench(ctx, 1025, 1024);
    bench(ctx, 4096, 1152);
  } else {
    accuracy(ctx, second.handle, 1025, 1024, bf, 3, true);
    accuracy(ctx, second.handle, 4096, 1152, bf, 3, true);
    if (mode == "test") {
      for (auto t : {bf, half_type, fp})
        for (int mask = 0; mask < 4; ++mask)
          accuracy(ctx, second.handle, 9, 37, t, mask, false);
      negative(ctx);
    }
  }
  std::cout << "PASS " << mode << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
