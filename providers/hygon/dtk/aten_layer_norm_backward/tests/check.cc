// Standalone test against a co-installed native DTK and linked ATen SDK.
#include "tests/devices/cuda_eager_fixture.h"
#include <cuda_fp16.h>
#include <infini/ops/contracts/layer_norm_backward.h>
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
using Op = contracts::LayerNormBackward;
using Words = std::vector<float>;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32, half_type = DataType::kFloat16;
const Policy candidate{std::string("hygon.aten.layer_norm_backward:") + Op::hash};
const std::string original = std::string("hygon.dtk.layer_norm_backward:") + Op::hash;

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
  Field x, dy, w, m, r, dx, dw, db;

  Batch(size_t n, size_t d, DataType t, bool shift)
      : rows(n), cols(d), type(t), x(t, n*d, shift), dy(t, n*d, shift), w(t, d, shift),
        m(fp, n, shift), r(fp, n, shift), dx(t, n*d, shift), dw(t, d, shift), db(t, d, shift) {
    std::mt19937 rng(86 + shift);
    for (size_t j = 0; j < d; ++j) w.set(j, (int(rng()%65)-32)/32.f);
    for (size_t i = 0; i < n; ++i) {
      double s = 0, q = 0;
      for (size_t j = 0; j < d; ++j) {
        const float v = (int(rng()%127)-63)/32.f;
        x.set(i*d+j, v);
        dy.set(i*d+j, (int(rng()%127)-63)/64.f);
        s += v;
        q += v*v;
      }
      m.set(i, s/d);
      r.set(i, 1/std::sqrt(q/d - s/d*s/d + 1e-6));
    }
    for (auto p : {&x, &dy, &m, &r, &w}) p->gpu.reset(p->host);
    reset();
  }

  void reset() {
    for (auto p : {&dx, &dw, &db}) p->gpu.reset(p->host);
    checked(cudaStreamSynchronize(nullptr));
  }

  Op::Args args(Device dev, int mask, bool weight, bool rank3) {
    std::vector<size_t> shape{rows, cols}, stats{rows, 1};
    if (rank3) {
      shape.insert(shape.begin(), 1);
      stats.insert(stats.begin(), 1);
    }
    Op::Args a{Tensor(dy.data(), shape, type, dev), Tensor(x.data(), shape, type, dev),
               Tensor(m.data(), stats, fp, dev), Tensor(r.data(), stats, fp, dev), {}, {}, {}, {}};
    if (weight) a.weight.emplace(Tensor(w.data(), {cols}, type, dev));
    if (mask & 1) a.grad_input.emplace(Tensor(dx.data(), shape, type, dev));
    if (mask & 2) a.grad_weight.emplace(Tensor(dw.data(), {cols}, type, dev));
    if (mask & 4) a.grad_bias.emplace(Tensor(db.data(), {cols}, type, dev));
    return a;
  }

  void verify(int mask, bool weight, const std::string &id) {
    for (auto p : {&x, &dy, &w, &m, &r}) p->unchanged();
    if (!(mask & 1)) dx.unchanged();
    if (!(mask & 2)) dw.unchanged();
    if (!(mask & 4)) db.unchanged();
    auto gx = dx.read(), gw = dw.read(), gb = db.read();
    std::vector<double> sw(cols), sb(cols);
    double maxima[3]{};
    auto check = [&](int index, double actual, double expected) {
      const double err = std::abs(actual - expected);
      const double relative = type == bf ? .00391 : type == fp ? 1e-5 : .00049;
      const double bound = (index == 0 ? 2e-5 : 5e-4) + relative * std::abs(expected);
      if (!(err <= bound)) {
        std::cerr << id << " output=" << index << " actual=" << actual
                  << " expected=" << expected << " bound=" << bound << std::endl;
        throw std::runtime_error("oracle mismatch");
      }
      maxima[index] = std::max(maxima[index], err);
    };
    for (size_t i = 0; i < rows; ++i) {
      const double mean = m.get(m.host, i), inv = r.get(r.host, i);
      double s = 0, dot = 0;
      for (size_t j = 0; j < cols; ++j) {
        const size_t k = i*cols+j;
        const double g = dy.get(dy.host, k);
        const double h = (x.get(x.host, k) - mean)*inv;
        const double v = g*(weight ? w.get(w.host, j) : 1);
        sw[j] += g*h;
        sb[j] += g;
        s += v;
        dot += v*h;
      }
      if (mask & 1) {
        for (size_t j = 0; j < cols; ++j) {
          const size_t k = i*cols+j;
          const double h = (x.get(x.host, k) - mean)*inv;
          const double v = double(dy.get(dy.host, k))*(weight ? w.get(w.host, j) : 1);
          check(0, dx.get(gx, k), inv*(v - (s + h*dot)/cols));
        }
      }
    }
    for (size_t j = 0; j < cols; ++j) {
      if (mask & 2) check(1, dw.get(gw,j), sw[j]);
      if (mask & 4) check(2, db.get(gb,j), sb[j]);
    }
    std::cout << "PASS " << id << " " << rows << " " << cols << " " << int(type)
              << " " << mask << " " << weight << " " << x.start << " max_abs "
              << maxima[0] << " " << maxima[1] << " " << maxima[2] << std::endl;
  }
};

void sync(const Context &ctx) {
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
}

Op::Attrs attrs(int mask) { return {bool(mask & 1), bool(mask & 2), bool(mask & 4)}; }

void accuracy(Context ctx, void *other, size_t rows, size_t cols, DataType t,
              int mask, bool weight, bool rank3) {
  auto &reg = sdk::global_registry();
  Batch first(rows, cols, t, false), second(rows, cols, t, true);
  auto a = first.args(ctx.device, mask, weight, rank3);
  auto native = reg.prepare<Op>(ctx, a, attrs(mask));
  require(native.provider_id() == original, "DTK default changed");
  native.run(ctx, a);
  sync(ctx);
  first.verify(mask, weight, original);
  auto plan = reg.prepare<Op>(ctx, a, attrs(mask), candidate);
  require(plan.provider_id() == candidate.provider_id && !plan.capture_safe(), "variant or capture");
  auto stream = ctx.stream;
  for (auto p : {&first, &second, &first}) {
    ctx.stream = p == &second ? other : stream;
    p->reset();
    plan.run(ctx, p->args(ctx.device, mask, weight, rank3));
    sync(ctx);
    p->verify(mask, weight, candidate.provider_id);
  }
}

// Probe the saved FP32 statistics with residuals that would disappear
// after BF16 conversion. Other rows isolate the parameter accumulator.
void precision(Context ctx) {
  Batch b(4096, 1152, bf, false);
  for (size_t i = 0; i < b.rows; ++i) {
    b.m.set(i, i == 0 ? 1.f + 0x1p-10f : 0.f);
    b.r.set(i, i == 1 ? 1.f + 0x1p-10f : 1.f);
    for (size_t j = 0; j < b.cols; ++j) {
      size_t k = i*b.cols+j;
      b.x.set(k, 1.f);
      float g = 0;
      switch (j % 3) {
      case 0: g = i == 0 ? 1.f : 0.f; break;
      case 1: g = i == 1 ? 1.f : i == 2 ? -1.f : 0.f; break;
      case 2: g = i == 3 ? 1.f : i == 4 ? 0x1p-10f : i == 5 ? -1.f : 0.f; break;
      }
      b.dy.set(k, g);
    }
  }
  for (auto p : {&b.x, &b.dy, &b.m, &b.r}) p->gpu.reset(p->host);
  b.reset();
  auto args = b.args(ctx.device, 6, false, true);
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, attrs(6), candidate);
  plan.run(ctx, args);
  sync(ctx);
  b.verify(6, false, plan.provider_id());
  const auto dw = b.dw.read(), db = b.db.read();
  for (size_t j = 0; j < b.cols; ++j) {
    require(b.dw.get(dw, j) == (j%3 == 0 ? -0x1p-10f : 0x1p-10f), "lost FP32 statistics");
    require(b.db.get(db, j) == (j%3 == 0 ? 1.f : j%3 == 1 ? 0.f : 0x1p-10f), "lost FP32 sum");
  }
  std::cout << "PASS FP32 mean, rstd and parameter residuals" << std::endl;
}

void negative(Context ctx) {
  auto &reg = sdk::global_registry();
  Batch b(2, 8, fp, false);
  auto a = b.args(ctx.device, 7, true, false);
  auto plan = reg.prepare<Op>(ctx, a, attrs(7), candidate);
  auto reject = [&](Op::Args bad) {
    require(!plan.run_if_supported(ctx, bad, attrs(7)), "bad binding accepted");
  };
  reject({a.grad_out,a.input,a.mean,a.rstd,a.weight,a.input,a.grad_weight,a.grad_bias});
  reject({a.grad_out,a.input,a.mean,a.rstd,a.weight,a.grad_input,a.weight,a.grad_bias});
  reject({a.grad_out,a.input,a.mean,a.rstd,a.weight,a.grad_input,a.grad_bias,a.grad_bias});
  Tensor overlap(static_cast<char *>(b.x.data()) + 4, {2,8}, fp, ctx.device);
  reject({a.grad_out,a.input,a.mean,a.rstd,a.weight,overlap,a.grad_weight,a.grad_bias});
  Tensor padded(b.x.data(), {2,8}, fp, ctx.device, {9,1});
  reject({a.grad_out,padded,a.mean,a.rstd,a.weight,a.grad_input,a.grad_weight,a.grad_bias});
  reject(b.args(ctx.device, 3, true, false));
  Context missing(ctx.device);
  require(!plan.run_if_supported(missing, a, attrs(7)), "missing stream");
  for (auto f : {&b.x,&b.dy,&b.m,&b.r,&b.w,&b.dx,&b.dw,&b.db}) f->unchanged();
  const auto pref = reg.resolve_preference<Op>(ctx, candidate);
  auto select = [&](const auto &) { return &pref; };
  require(reg.prepare_preferred<Op>(ctx, a, attrs(7), select).provider_id() == candidate.provider_id,
          "preference ignored");
  Batch wide(2, 65536, bf, false);
  auto args = wide.args(ctx.device, 6, true, false);
  auto fallback = reg.prepare_preferred<Op>(ctx, args, attrs(6), select);
  require(fallback.provider_id() == original, "fallback missing");
  fallback.run(ctx, args);
  sync(ctx);
  wide.verify(6, true, original);
  std::cout << "PASS layout, aliases, mask, stream, preference and fallback" << std::endl;
}

void bench(Context ctx, size_t rows, size_t cols, int mask) {
  Batch batch(rows, cols, bf, false);
  auto a = batch.args(ctx.device, mask, true, true);
  auto &reg = sdk::global_registry();
  auto base = reg.prepare<Op>(ctx, a, attrs(mask));
  auto aten = reg.prepare<Op>(ctx, a, attrs(mask), candidate);
  require(base.provider_id() == original && aten.provider_id() == candidate.provider_id, "bench IDs");
  for (int repeat : {1, 12}) {
    for (int i = -6; i < 30; ++i) {
      for (int j = 0; j < 2; ++j) {
        auto &plan = ((i + j) % 2) ? base : aten;
        auto start = std::chrono::steady_clock::now();
        for (int k = 0; k < repeat; ++k) plan.run(ctx, a);
        sync(ctx);
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (i >= 0)
          std::cout << "TIME " << rows << " " << cols << " " << mask << " " << repeat
                    << " " << i << " " << plan.provider_id() << " "
                    << std::chrono::duration<double, std::micro>(elapsed).count()/repeat << "\n";
      }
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
  for (auto n : {4096, 4095, 1025, 577}) {
    const int d = n >= 4095 ? 1152 : 1024;
    for (int mask : {7, 1, 6}) {
      if (mode == "bench") bench(ctx, n, d, mask);
      else accuracy(ctx, second.handle, n, d, bf, mask, true, true);
    }
  }
  if (mode == "test") {
    for (auto t : {bf, half_type, fp})
      for (int mask = 0; mask < 8; ++mask)
        for (bool weight : {false, true})
          accuracy(ctx, second.handle, 9, 37, t, mask, weight, false);
    precision(ctx);
    negative(ctx);
  }
  std::cout << "PASS " << mode << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
