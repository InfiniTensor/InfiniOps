// Standalone test against a co-installed native DTK and linked ATen SDK.
#include "tests/devices/cuda_eager_fixture.h"
#include <cuda_fp16.h>
#include <infini/ops/contracts/gelu_backward.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::GeluBackward;
using Words = std::vector<float>;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32, half_type = DataType::kFloat16;
const Policy candidate{std::string("hygon.aten.gelu_backward:") + Op::hash};
const std::string original = std::string("hygon.dtk.gelu_backward:") + Op::hash;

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
  Field x, g, y;

  Batch(size_t r, size_t c, DataType t, bool shifted)
      : rows(r), cols(c), x(t, r*c, shifted), g(t, r*c, shifted), y(t, r*c, shifted) {
    unsigned seed = shifted ? 521 : 143;
    for (size_t i = 0; i < r*c; ++i) {
      seed = 1664525u * seed + 1013904223u;
      x.set(i, (int((seed >> 16) % 769) - 384) / 64.f);
      g.set(i, (int(seed % 113) - 56) / 32.f);
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float huge = t == half_type ? 65504.f : 1.e20f;
    const float special[] = {-huge, huge, -inf, inf, NAN, -0.f, 0.f, 1.f, -1.f, 0.f};
    for (size_t i = 0; i < 10 && i < r*c; ++i) {
      x.set(i, special[i]);
      g.set(i, i == 7 ? inf : i == 8 ? NAN : i == 9 ? 2.f : 1.f);
    }
    x.gpu.reset(x.host);
    g.gpu.reset(g.host);
    checked(cudaStreamSynchronize(nullptr));
  }

  Op::Args args(Device device) {
    auto view = [&](Field &f) { return Tensor(f.data(), {1, rows, cols}, f.type, device); };
    return {view(g), view(x), view(y)};
  }
  Words verify(bool approx, const char *tag) {
    x.unchanged();
    g.unchanged();
    auto result = y.read();
    double max_abs = 0, sum = 0;
    size_t finite = 0, errors = 0;
    const double alpha = std::sqrt(2 / std::acos(-1.));
    for (size_t i = 0; i < rows*cols; ++i) {
      const double v = x.get(x.host, i), dy = g.get(g.host, i);
      const double t = approx ? std::tanh(alpha*v*(1 + 0.044715*v*v)) : std::erf(v/std::sqrt(2.));
      const double dt = approx ? alpha*(1-t*t)*(1+3*0.044715*v*v) : alpha*std::exp(-v*v/2);
      const double expected = dy*(1+t+v*dt)/2, actual = y.get(result, i);
      if (!std::isfinite(expected)) {
        if (!(std::isnan(expected) ? std::isnan(actual) : actual == expected)) ++errors;
        continue;
      }
      ++finite;
      const double diff = std::abs(actual-expected);
      const double rel = x.type == bf ? 0.004 : x.type == fp ? 1e-6 : 0.00049;
      if (!(diff <= 2e-6 + rel*std::abs(expected))) ++errors;
      if ((i < 2 || i == 9) && actual != expected) ++errors;
      max_abs = std::max(max_abs, diff);
      sum += diff;
    }
    std::cout << "REF " << rows << " " << cols << " " << int(x.type) << " " << approx
              << " " << x.start << " " << tag << " " << max_abs << " " << sum/finite
              << " " << finite << " " << errors << std::endl;
    require(!errors, "FP64 or special-value mismatch");
    return result;
  }
};

void sync(const Context &ctx) {
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
}

void exercise(Context c, void *other, size_t rows, size_t cols, DataType type,
              bool approx, bool timed, bool rebind) {
  auto &reg = sdk::global_registry();
  Batch data(rows, cols, type, false);
  auto args = data.args(c.device);
  const Op::Attrs attrs{approx};
  auto base = reg.prepare<Op>(c, args, attrs);
  auto plan = reg.prepare<Op>(c, args, attrs, candidate);
  require(base.provider_id() == original && plan.provider_id() == candidate.provider_id, "wrong route");
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "plan properties");
  base.run(c, args);
  sync(c);
  const auto old = data.verify(approx, "dtk");
  data.y.gpu.reset(data.y.host);
  checked(cudaStreamSynchronize(nullptr));
  plan.run(c, args);
  sync(c);
  const auto now = data.verify(approx, "aten");
  size_t changed = 0;
  for (size_t i = 0; i < rows*cols; ++i) {
    const auto offset = data.y.start + i*data.y.step;
    changed += std::memcmp(reinterpret_cast<const char *>(old.data()) + offset,
                           reinterpret_cast<const char *>(now.data()) + offset, data.y.step) != 0;
  }
  std::cout << "BITS " << rows << " " << cols << " " << int(type) << " " << approx
            << " " << changed << " " << rows*cols << std::endl;
  if (rebind) {
    Batch shifted(rows, cols, type, true);
    Context d(c.device);
    d.stream = other;
    plan.run(d, shifted.args(c.device));
    sync(d);
    shifted.verify(approx, "shifted");
    data.y.gpu.reset(data.y.host);
    checked(cudaStreamSynchronize(nullptr));
    plan.run(c, args);
    sync(c);
    require(!std::memcmp(data.y.read().data(), now.data(), data.y.gpu.bytes()), "restore");
  }
  if (!timed) return;
  auto sample = [&](auto &p) {
    const auto start = std::chrono::steady_clock::now();
    p.run(c, args);
    sync(c);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
  };
  for (int i = -8; i < 60; ++i) {
    double a, b;
    if (i%2) { a = sample(base); b = sample(plan); }
    else { b = sample(plan); a = sample(base); }
    if (i >= 0) std::cout << "PAIR " << rows << " " << cols << " " << int(type) << " "
                          << approx << " " << i << " " << a << " " << b << "\n";
  }
  data.x.unchanged();
  data.g.unchanged();
  require(!std::memcmp(data.y.read().data(), now.data(), data.y.gpu.bytes()), "timed result");
}

void negative(Context c) {
  auto &reg = sdk::global_registry();
  Batch batch(2, 8, fp, false);
  auto a = batch.args(c.device);
  auto plan = reg.prepare<Op>(c, a, {true}, candidate);
  for (auto *f : {&batch.x, &batch.g}) {
    for (int delta : {0, 4}) {
      Tensor alias(static_cast<char *>(f->data()) + delta, {1,2,8}, fp, c.device);
      require(!plan.run_if_supported(c, {a.grad_output, a.input, alias}, {true}), "output alias");
    }
  }
  for (int i = 0; i < 3; ++i) {
    Tensor bad(i == 0 ? batch.g.data() : i == 1 ? batch.x.data() : batch.y.data(),
               {1,2,8}, fp, c.device, {16,1,2});
    Op::Args q{i == 0 ? bad : a.grad_output, i == 1 ? bad : a.input, i == 2 ? bad : a.grad_input};
    require(!reg.can_prepare<Op>(c, q, {true}, candidate), "non-contiguous accepted");
  }
  const Context missing(c.device);
  require(!plan.run_if_supported(missing, a, {true}), "missing stream");
  require(!plan.run_if_supported(c, a, {false}), "changed attributes");
  batch.y.unchanged();
  const auto pref = reg.resolve_preference<Op>(c, candidate);
  auto select = [&](const auto &) { return &pref; };
  require(reg.prepare_preferred<Op>(c, a, {true}, select).provider_id() == candidate.provider_id, "preference");
  auto fallback = reg.prepare_preferred<Op>(missing, a, {true}, select);
  require(fallback.provider_id() == original, "fallback");
  fallback.run(missing, a);
  sync(missing);
  batch.verify(true, "fallback");
  std::cout << "PASS rejects and fallback" << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "isolate one Hygon device");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context c(Device(Device::Type::kHygon, 0));
  c.stream = first.handle;
  std::cout << "STREAMS " << c.stream << " " << second.handle << " " << original << " "
            << candidate.provider_id << std::endl;
  const std::string mode = argc > 1 ? argv[1] : "test";
  const bool timed = mode == "bench";
  if (mode == "test") {
    negative(c);
    for (auto t : {bf, fp, half_type})
      for (bool approx : {false, true})
        exercise(c, second.handle, 9, 37, t, approx, false, true);
  }
  exercise(c, second.handle, 4096, 4304, bf, true, timed, !timed);
  exercise(c, second.handle, 1025, 4096, bf, false, timed, !timed);
  exercise(c, second.handle, 316, 10240, bf, true, timed, !timed);
  if (timed) {
    exercise(c, second.handle, 305, 10240, bf, true, true, false);
    exercise(c, second.handle, 256, 4096, bf, false, true, false);
    exercise(c, second.handle, 4095, 4304, bf, true, true, false);
    exercise(c, second.handle, 1024, 4096, bf, false, true, false);
    exercise(c, second.handle, 1026, 4096, bf, false, true, false);
  }
  std::cout << "PASS " << mode << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
