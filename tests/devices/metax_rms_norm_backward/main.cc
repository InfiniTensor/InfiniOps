#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

namespace {
unsigned launches, fail_at;
bool stale;
mcStream_t last_stream;
const void *last_kernel;
} // namespace

// Inject a recycled context handle and a real invalid launch only in this test.
extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  auto status = __real_mcCtxGetId(ctx, id);
  if (stale && status == mcSuccess) *id ^= 1;
  return status;
}

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block,
                                          void **args, size_t bytes, mcStream_t stream) {
  if (++launches == fail_at) block = dim3(0);
  last_kernel = fn;
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::RmsNormBackward;
using Bits = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const std::string id = "metax_maca.metax.normalization.rms_norm_backward.rows";

float fp(Bits x) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Bits round_bf(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const auto low = bits & 0xffff;
  return (bits >> 16) + (low > 32768 || (low == 32768 && (bits & 65536)));
}

template<class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};

  explicit Storage(size_t n) : host(n + 2, T(0x5555)) {
    void *raw{};
    check(mcMalloc(&raw, bytes()));
    memory.reset(raw);
  }
  size_t bytes() const { return host.size() * sizeof(T); }
  T *ptr(size_t shift = 1) const { return static_cast<T *>(memory.get()) + shift; }
  void upload() const { check(mcMemcpy(ptr(0), host.data(), bytes(), mcMemcpyHostToDevice)); }
  std::vector<T> read() const {
    auto values = host;
    check(mcMemcpy(values.data(), ptr(0), bytes(), mcMemcpyDeviceToHost));
    return values;
  }
};

void check_context(const sdk::Registry &registry, sdk::Plan<Op> &plan, Context ctx,
                   const Op::Args &a, const Op::Attrs &attrs) {
  launches = 0;
  auto reject = [&](const Context &other, const Op::Args &args) {
    require(!plan.run_if_supported(other, args, attrs), "invalid binding");
    require(!launches, "rejected binding launched");
  };
  stale = true;
  reject(ctx, a);
  stale = false;
  auto other = ctx;
  other.stream = nullptr;
  reject(other, a);
  mcCtx_t primary{}, alternate{};
  check(mcCtxGetCurrent(&primary));
  check(mcCtxCreate(&alternate, 0, ctx.device.index()));
  {
    Stream stream;
    other.stream = stream.value;
    const auto t = a.x.size(0), d = a.x.size(1);
    Storage<Bits> x(t*d), g(t*d), w(d), dx(t*d), dw(d);
    Storage<float> r(t);
    Op::Args fresh{Tensor(g.ptr(), {t,d}, bf, ctx.device), Tensor(x.ptr(), {t,d}, bf, ctx.device),
                   Tensor(w.ptr(), {d}, bf, ctx.device), Tensor(r.ptr(), {t}, DataType::kFloat32, ctx.device),
                   Tensor(dx.ptr(), {t,d}, bf, ctx.device), Tensor(dw.ptr(), {d}, bf, ctx.device)};
    require(bool(registry.can_prepare<Op>(other, fresh, attrs, {id})), "valid second context");
    reject(other, fresh);
    check(mcCtxSetCurrent(primary));
    require(!registry.can_prepare<Op>(other, a, attrs, {id}), "foreign stream prepared");
    reject(other, a);
    check(mcCtxSetCurrent(alternate));
  }
  check(mcCtxDestroy(alternate));
  check(mcCtxSetCurrent(primary));
  check(mcGetLastError());
}

// Exact powers of two expose reassociation that random BF16 comparisons miss.
// A unit added to 2^30 before cancellation disappears in FP32.
void check_order(const sdk::Registry &reg, Context ctx, int mode) {
  constexpr size_t t = 17, d = 4096;
  Storage<Bits> g(t*d), x(t*d), w(d), dx(t*d), dw(d);
  Storage<float> r(t);
  std::fill_n(g.host.begin() + 1, t*d, 0);
  std::fill_n(x.host.begin() + 1, t*d, round_bf(1.f));
  std::fill_n(w.host.begin() + 1, d, round_bf(mode ? 0.f : 1.f));
  std::fill_n(r.host.begin() + 1, t, 1.f);
  auto put = [&](size_t i, size_t j, float v) { g.host[1 + i*d + j] = round_bf(v); };
  constexpr float big = 0x1p30f;
  // dW: stride-eight chains, then pair lanes at distances 4, 2 and 1.
  put(0, 100, big); put(1, 100, 1); put(8, 100, -big);
  put(0, 101, big); put(2, 101, 1); put(4, 101, -big);
  put(0, 102, big); put(1, 102, 1); put(2, 102, -big);
  put(0, 103, big); put(8, 103, 1); put(16, 103, -big);
  // dX: stride-512 chain, XOR distance 16, then sequential subgroup totals.
  put(9, 0, big); put(9, 1, 1); put(9, 512, -big);
  put(10, 0, big); put(10, 1, 1); put(10, 16, -big);
  put(11, 0, big); put(11, 32, -big); put(11, 64, 1);
  g.host[1 + 12*d + 104] = 0xffc1;
  g.host[1 + 13*d + 105] = 0x7f80;
  g.host[1 + 14*d + 106] = 0xff80;
  g.upload();
  x.upload();
  w.upload();
  r.upload();
  dw.upload();
  const Op::Attrs attrs{1.e-6f, mode};
  Op::Args a{Tensor(g.ptr(), {t,d}, bf, ctx.device), Tensor(x.ptr(), {t,d}, bf, ctx.device),
             Tensor(w.ptr(), {d}, bf, ctx.device), Tensor(r.ptr(), {t}, DataType::kFloat32, ctx.device),
             Tensor(dx.ptr(), {t,d}, bf, ctx.device), {}};
  std::vector<Bits> first;
  for (bool weight : {false, true}) {
    dx.upload();
    if (weight) a.dw.emplace(Tensor(dw.ptr(), {d}, bf, ctx.device));
    auto plan = reg.prepare<Op>(ctx, a, attrs, {id});
    launches = 0;
    if (weight) {
      auto alias = a;
      alias.dw.emplace(a.w);
      require(!plan.run_if_supported(ctx, alias, attrs) && !launches, "aliased dW");
    }
    plan.run(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 1u + weight, "optional dW launch count");
    const auto y = dx.read(), z = dw.read();
    for (size_t i : {9, 10, 11})
      require(y[1 + i*d + 7] == round_bf(-1.f / d), "dX reduction order");
    require(y[1 + 12*d] == 0x7fc0 && y[1 + 13*d] == 0xff80 &&
            y[1 + 14*d] == 0x7f80, "dX nonfinite");
    if (!weight) {
      require(z == dw.host, "dW changed");
      first = y;
    } else {
      require(y == first, "dW request changed dX");
      for (size_t j : {100, 101, 102}) require(z[1+j] == round_bf(1.f), "dW fold order");
      require(z[104] == 0, "dW chain order");
      require(z[105] == 0x7fc0 && z[106] == 0x7f80 && z[107] == 0xff80, "dW nonfinite");
    }
  }
  std::cout << "PASS ordered dX/dW and nonfinite mode=" << mode << std::endl;
}

void exercise(const sdk::Registry &reg, Context ctx, size_t t, size_t d,
              int mode, bool weight, size_t pad = 0) {
  const auto pitch = d + pad;
  Storage<Bits> x(t*pitch), g(t*d), w(d), dx(t*d), dw(d);
  Storage<float> r(t);
  std::mt19937 rng(901 + t + d);
  auto sample = [&] { return round_bf((int(rng() % 20001) - 10000) * .00013f); };
  for (auto &v : x.host) v = sample();
  for (auto &v : g.host) v = sample();
  for (auto &v : w.host) v = sample();
  for (size_t i = 0; i < t; ++i) {
    double square = 0;
    for (size_t j = 0; j < d; ++j) {
      const double v = fp(x.host[1 + i*pitch + j]);
      square += v*v;
    }
    r.host[1+i] = 1.0 / std::sqrt(square / d + 1.e-6);
  }
  x.upload();
  g.upload();
  w.upload();
  r.upload();
  dx.upload();
  dw.upload();
  const auto args = [&](size_t off) {
    Op::Args a{Tensor(g.ptr(), {t,d}, bf, ctx.device),
               Tensor(x.ptr(), {t,d}, bf, ctx.device, {long(pitch),1}),
               Tensor(w.ptr(), {d}, bf, ctx.device), Tensor(r.ptr(), {t}, DataType::kFloat32, ctx.device),
               Tensor(dx.ptr(off), {t,d}, bf, ctx.device), {}};
    if (weight) a.dw.emplace(Tensor(dw.ptr(off), {d}, bf, ctx.device));
    return a;
  };
  Op::Attrs attrs{1.e-6f, mode};
  const auto a = args(1);
  if (t > 1024 || d > 5120) {
    require(bool(Op::validate(ctx, a, attrs, true)), "boundary metadata");
    require(!reg.can_prepare<Op>(ctx, a, attrs, {id}), "out-of-range provider");
    std::cout << "REJECT " << t << "x" << d << std::endl;
    return;
  }
  auto plan = reg.prepare<Op>(ctx, args(0), attrs, {id});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "plan");
  if (t == 119 && d == 2560 && !mode && weight) {
    require(!reg.can_prepare<Op>(ctx, a, {0.f, 0}, {id}), "eps");
    require(!reg.can_prepare<Op>(ctx, a, {1.e-6f, 2}, {id}), "mode");
    require(!plan.run_if_supported(ctx, {a.dy,a.x,a.w,a.r,a.dy,a.dw}, attrs), "alias");
    require(!plan.run_if_supported(ctx, {a.dy,a.x,a.w,a.r,a.dx,{}}, attrs), "lost dw");
    const Tensor transposed(g.ptr(), {t,d}, bf, ctx.device, {1,long(t)});
    const Op::Args strided{transposed, a.x, a.w, a.r, a.dx, a.dw};
    require(bool(Op::validate(ctx, strided, attrs, true)), "strided metadata");
    require(!reg.can_prepare<Op>(ctx, strided, attrs, {id}), "strided gradient");
    check_context(reg, plan, ctx, a, attrs);
    for (unsigned failure : {1u, 2u}) {
      launches = 0;
      fail_at = failure;
      bool threw = false;
      try { plan.run_if_supported(ctx, a, attrs); }
      catch (const std::runtime_error &) { threw = true; }
      fail_at = 0;
      require(threw && launches == failure && mcGetLastError() == mcSuccess, "launch error");
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      require(dw.read() == dw.host, "failed weight write");
      if (failure == 1) require(dx.read() == dx.host, "failed input write");
    }
    // Pre-existing launch errors must stop the next submission before dX.
    void *params[16]{};
    unsigned long long zeros[16]{};
    for (auto &param : params) param = zeros;
    auto error = __real_mcLaunchKernel(last_kernel, dim3(1), dim3(0), params, 0,
                                       static_cast<mcStream_t>(ctx.stream));
    require(error != mcSuccess && mcPeekAtLastError() == error, "error injection");
    launches = 0;
    bool stopped = false;
    try { plan.run(ctx, a); }
    catch (const std::runtime_error &) { stopped = true; }
    require(stopped && !launches && mcGetLastError() == mcSuccess, "pending error");
    std::cout << "PASS context, stale ID, errors before and during dX/dW" << std::endl;
  }
  Stream second;
  ctx.stream = second.value;
  launches = 0;
  plan.run(ctx, a);
  check(mcStreamSynchronize(second.value));
  require(launches == 1u + weight && last_stream == second.value, "unexpected submissions");
  const auto y = dx.read(), z = dw.read();
  require(x.read() == x.host && g.read() == g.host && r.read() == r.host && w.read() == w.host, "input");
  require(y.front() == dx.host.front() && y.back() == dx.host.back() &&
          z.front() == dw.host.front() && z.back() == dw.host.back(), "guard");
  if (!weight) require(z == dw.host, "optional weight written");

  // Independent FP64 reductions, retaining the prescribed BF16 round trips.
  std::vector<double> dw_ref(d);
  std::vector<float> u(d), p(d);
  auto close = [](Bits got, double ref) {
    require(std::abs(fp(got) - ref) <= .00393 * std::abs(ref) + 5.e-5, "reference");
  };
  for (size_t i = 0; i < t; ++i) {
    const float inv = r.host[1+i];
    double dot = 0.;
    for (size_t j = 0; j < d; ++j) {
      const float dy = fp(g.host[1 + i*d + j]), gamma = fp(w.host[1+j]);
      u[j] = fp(x.host[1 + i*pitch + j]) * inv;
      p[j] = mode ? dy * (1.f + gamma) : fp(round_bf(dy * gamma));
      dot += double(u[j]) * p[j];
      dw_ref[j] += double(dy) * (mode ? u[j] : fp(round_bf(u[j])));
    }
    for (size_t j = 0; j < d; ++j)
      close(y[1 + i*d + j], inv * (p[j] - u[j] * (dot / d)));
  }
  if (weight)
    for (size_t j = 0; j < d; ++j) close(z[1+j], dw_ref[j]);
  std::cout << "PASS " << t << "x" << d << " mode=" << mode << " dw=" << weight << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "select one visible device");
  char pci[64]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), 0));
  if (argc > 1) require(std::string(pci) == argv[1], "PCI mismatch");
  std::cout << "visible=" << count << " PCI=" << pci << std::endl;
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream stream;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = stream.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  exercise(reg, ctx, 1025, 128, 0, true);
  exercise(reg, ctx, 1, 5121, 1, false);
  for (int mode : {0, 1}) {
    check_order(reg, ctx, mode);
    for (bool weight : {false, true}) {
      exercise(reg, ctx, 119, 2560, mode, weight);
      exercise(reg, ctx, 120, 4096, mode, weight);
      exercise(reg, ctx, 316, 5120, mode, weight);
      exercise(reg, ctx, 330, 4096, mode, weight, 17);
    }
    for (size_t d : {4, 127, 129, 255, 256, 257, 1023, 1025, 4095, 4097, 5119})
      exercise(reg, ctx, 9, d, mode, true, 3);
  }
}
