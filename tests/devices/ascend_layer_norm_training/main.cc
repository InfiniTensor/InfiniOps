#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#ifdef LN_HOST
#include <acl/acl.h>
namespace infini::ops::sdk {
void register_assembled_providers(Registry &);
}
#endif

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
using Half = infini::rt::Float16;
using BFloat = infini::rt::BFloat16;
constexpr auto fp32 = DataType::kFloat32;
const Policy forward{"ascend_vector.ascend.normalization.layer_norm_training.rows"};
const Policy backward{"ascend_vector.ascend.normalization.layer_norm_backward.rows"};

template<class T> T pack(float value) {
  if constexpr (std::is_same_v<T, float>) return value;
  else return T::FromFloat(value);
}
template<class T> float unpack(T value) {
  if constexpr (std::is_same_v<T, float>) return value;
  else return value.ToFloat();
}
void sync(const Context &c) {
#ifndef LN_HOST
  check(rt::StreamSynchronize(static_cast<rt::Stream>(c.stream)), "synchronize LayerNorm");
#endif
}

struct Memory {
  void *base = nullptr;
  explicit Memory(size_t bytes) {
    if (!bytes) return;
#ifdef LN_HOST
    require(!posix_memalign(&base, 64, bytes), "host allocation failed");
#else
    check(rt::Malloc(&base, bytes), "device allocation failed");
#endif
  }
  Memory(const Memory &) = delete;
  ~Memory() {
#ifdef LN_HOST
    std::free(base);
#else
    if (base) rt::Free(base);
#endif
  }
};

template<class T> struct Field {
  size_t size;
  Memory mem;
  std::vector<T> initial;
  explicit Field(size_t n) : size(n), mem((n + 16) * sizeof(T)), initial(n + 16, pack<T>(-97)) {}
  void upload() {
#ifdef LN_HOST
    std::memcpy(mem.base, initial.data(), initial.size() * sizeof(T));
#else
    check(rt::Memcpy(mem.base, initial.data(), initial.size() * sizeof(T), rt::kMemcpyHostToDevice), "upload");
#endif
  }
  std::vector<T> read() const {
    auto data = initial;
#ifdef LN_HOST
    std::memcpy(data.data(), mem.base, data.size() * sizeof(T));
#else
    check(rt::Memcpy(data.data(), mem.base, data.size() * sizeof(T), rt::kMemcpyDeviceToHost), "read");
#endif
    for (size_t i = size; i < data.size(); ++i)
      require(unpack(data[i]) == -97, "overwrote guard after tail");
    return data;
  }
  void unchanged() const {
    const auto data = read();
    require(!std::memcmp(data.data(), initial.data(), data.size() * sizeof(T)), "unexpected write");
  }
};

template<class T> void near(T actual, double ref, const char *name, size_t i) {
  const double got = unpack(actual);
  const double expected = unpack(pack<T>(float(ref)));
  if (got == expected || (std::isnan(got) && std::isnan(expected))) return;
  const double rel = std::is_same_v<T, BFloat> ? 0.00782 : sizeof(T) == 2 ? 0.00098 : 0.00002;
  if (std::isfinite(got) && std::isfinite(expected) &&
      std::abs(got - expected) <= 2e-5 + rel * std::abs(expected)) return;
  std::cerr << name << '[' << i << "] got=" << std::setprecision(10) << got
            << " reference=" << expected << '\n';
  throw std::runtime_error("numerical mismatch");
}

template<class T> struct Case {
  static constexpr auto dtype = sizeof(T) == 4 ? fp32 :
      std::is_same_v<T, Half> ? DataType::kFloat16 : DataType::kBFloat16;
  size_t r, n;
  Field<T> x, dy, w, b, y, dx, dw, db;
  Field<float> m, s;
  Device device;
  Tensor::Shape shape, stats;
  int affine, mask;
  Case(Device device, size_t rows, size_t width, int affine, int mask, int seed, bool rank3)
      : r(rows), n(width), x(r*n), dy(r*n), w(n), b(n), y(r*n), dx(r*n), dw(n), db(n),
        m(r), s(r), device(device), shape{r,n}, stats{r,1}, affine(affine), mask(mask) {
    if (rank3) {
      const size_t batch = r % 3 == 0 ? 3 : 1;
      shape = {batch,r/batch,n};
      stats = {batch,r/batch,1};
    }
    std::mt19937 rng(seed);
    for (size_t j = 0; j < n; ++j) {
      w.initial[j] = pack<T>((int(rng()%25)-8) / 8.f);
      b.initial[j] = pack<T>((int(rng()%17)-8) / 16.f);
    }
    for (size_t k = 0; k < r*n; ++k) {
      float v = (int(rng()%1025)-512) / 128.f;
      if (seed == 0) {
        // Constant, large nearly equal, and alternating signs at storage extremes.
        if (k < n) v = 2;
        else if (k < 2*n) v = 4096 + (k%2)*32;
        else if (k < 3*n) v = (k%2 ? 1 : -1) * (dtype == DataType::kFloat16 ? 65504.f : 1.e15f);
      }
      if (seed == 1001 && k % n == 0) {
        if (k == 0) v = -0.f;
        if (k == n) v = std::numeric_limits<float>::quiet_NaN();
        if (k == 2*n) v = std::numeric_limits<float>::infinity();
        if (k == 3*n) v = -std::numeric_limits<float>::infinity();
      }
      x.initial[k] = pack<T>(v);
      dy.initial[k] = pack<T>((int(rng()%129)-64) / 128.f);
    }
    for (auto *f : {&x,&dy,&w,&b,&y,&dx,&dw,&db}) f->upload();
    m.upload();
    s.upload();
  }
  Tensor tensor(const Field<T> &f) const { return Tensor(f.mem.base, shape, dtype, device); }
  std::optional<Tensor> vec(const Field<T> &f, int enabled) const {
    if (!enabled) return {};
    return Tensor(f.mem.base, {n}, dtype, device);
  }
  F::Args fwd() const {
    return {tensor(x), vec(w,affine&1), vec(b,affine&2), tensor(y),
            Tensor(m.mem.base, stats, fp32, device), Tensor(s.mem.base, stats, fp32, device)};
  }
  B::Args bwd() const {
    auto f = fwd();
    return {tensor(dy), tensor(x), f.mean, f.rstd, f.weight,
            mask&1 ? std::optional<Tensor>(tensor(dx)) : std::nullopt, vec(dw,mask&2), vec(db,mask&4)};
  }
  B::Attrs flags() const { return {bool(mask&1),bool(mask&2),bool(mask&4)}; }

  // Independent FP64 population moments. Differentiate using the *saved* FP32
  // statistics, with a separate column accumulator for each parameter.
  void verify(double eps, bool replaced = false) const {
    auto mean = m.read(), inv = s.read();
    auto output = y.read(), grad = dx.read(), gw = dw.read(), gb = db.read();
    std::vector<double> dg(n), dbeta(n), z(n), g(n);
    for (size_t row = 0; row < r; ++row) {
      const size_t base = row*n;
      double mu = 0, variance = 0;
      for (size_t j = 0; j < n; ++j) mu += unpack(x.initial[base+j]);
      mu /= n;
      for (size_t j = 0; j < n; ++j) {
        const double d = unpack(x.initial[base+j]) - mu;
        variance += d*d;
      }
      const double rs = 1/std::sqrt(variance/n + eps);
      if (replaced) {
        require(mean[row] == m.initial[row] && inv[row] == s.initial[row], "modified saved stats");
      } else {
        near(mean[row], mu, "mean", row);
        near(inv[row], rs, "rstd", row);
        if (rs > 0 && std::isfinite(rs))
          require(std::abs(inv[row]/rs - 1) < 2e-5, "rstd relative error");
      }
      double sum = 0, dot = 0;
      for (size_t j = 0; j < n; ++j) {
        const double v = unpack(x.initial[base+j]), d = unpack(dy.initial[base+j]);
        const double gamma = affine&1 ? unpack(w.initial[j]) : 1;
        const double beta = affine&2 ? unpack(b.initial[j]) : 0;
        near(output[base+j], (v-mu)*rs*gamma+beta, "y", base+j);
        z[j] = (v-mean[row])*inv[row];
        g[j] = d*gamma;
        sum += g[j];
        dot += g[j]*z[j];
        dg[j] += d*z[j];
        dbeta[j] += d;
      }
      if (mask&1)
        for (size_t j = 0; j < n; ++j)
          near(grad[base+j], inv[row]*(g[j]-(sum+z[j]*dot)/n), "dx", base+j);
    }
    for (size_t j = 0; j < n; ++j) {
      if (mask&2) near(gw[j], dg[j], "dgamma", j);
      if (mask&4) near(gb[j], dbeta[j], "dbeta", j);
    }
    if (!(mask&1)) dx.unchanged();
    if (!(mask&2)) dw.unchanged();
    if (!(mask&4)) db.unchanged();
    x.unchanged(); dy.unchanged(); w.unchanged(); b.unchanged();
  }
};

template<class Fun> void reject(Fun f) {
  try { f(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("accepted invalid binding");
}

template<class T>
void regression(const sdk::Registry &registry, Context c, size_t r, size_t n,
                int affine, int mask, double eps, int seed, bool rank3) {
  Case<T> a(c.device,r,n,affine,mask,seed,rank3);
  const size_t partials = r <= 8 ? 0 : std::min<size_t>(r,48) * ((n+63)/64) * 64 *
      (int(bool(mask&2))+int(bool(mask&4))) * sizeof(float);
  const size_t bytes = partials ? partials + 31 : 0;
  // The default FP32 path can run without a workspace allocator.
  if constexpr (std::is_same_v<T, float>) {
    if (bytes)
      require(!registry.can_prepare<B>(c,a.bwd(),a.flags(),backward),
              "admitted scratchless FP32 reduction");
  }
  Memory scratch(bytes);
  c.workspace = scratch.base;
  c.workspace_size_in_bytes = bytes;
  auto f = registry.prepare<F>(c,a.fwd(),{eps},forward);
  auto b = registry.prepare<B>(c,a.bwd(),a.flags(),backward);
  require(f.provider_id() == forward.provider_id && b.provider_id() == backward.provider_id,
          "wrong implementation");
  require(!f.workspace_size_in_bytes() && b.workspace_size_in_bytes() == bytes, "wrong workspace");
  if (n == 67 && mask == 7 && affine == 3) {
    const auto fa = a.fwd();
    reject([&]{ f.run(c,{fa.input,fa.weight,fa.bias,fa.input,fa.mean,fa.rstd}); });
    reject([&]{ f.run(c,{fa.input,fa.weight,fa.bias,fa.out,fa.mean,fa.mean}); });
    Tensor strided(a.x.mem.base,{r,n},a.dtype,c.device,{static_cast<std::ptrdiff_t>(n+1),1});
    require(!F::validate(c,{strided,fa.weight,fa.bias,fa.out,fa.mean,fa.rstd},{eps},true),
            "strided input accepted");
    require(!F::validate(c,a.fwd(),{-1},true) &&
            !F::validate(c,a.fwd(),{NAN},true), "invalid eps accepted");
    auto ba = a.bwd();
    require(!B::validate(c,{strided,ba.input,ba.mean,ba.rstd,ba.weight,
                             ba.grad_input,ba.grad_weight,ba.grad_bias},a.flags(),true),
            "strided grad_out accepted");
    auto offset = Tensor(static_cast<T *>(a.x.mem.base)+1,a.shape,a.dtype,c.device);
    reject([&]{ f.run(c,{fa.input,fa.weight,fa.bias,offset,fa.mean,fa.rstd}); });
    reject([&]{ b.run(c,ba,{false,true,true}); });
    ba.grad_bias.emplace(*ba.grad_weight);
    reject([&]{ b.run(c,ba); });
    auto alias = a.bwd();
    alias.grad_input.emplace(alias.grad_out);
    reject([&]{ b.run(c,alias); });
    auto missing = a.bwd();
    missing.grad_weight.reset();
    reject([&]{ b.run(c,missing); });
    auto bad = c;
    bad.workspace = a.x.mem.base;
    reject([&]{ b.run(bad,a.bwd()); });
    bad = c;
    --bad.workspace_size_in_bytes;
    reject([&]{ b.run(bad,a.bwd()); });
    bad = c;
    bad.stream = nullptr;
    reject([&]{ f.run(bad,a.fwd()); });
    sync(c);
    a.x.unchanged(); a.dy.unchanged(); a.y.unchanged(); a.dx.unchanged();
  }
  if (n == 67) {
    Case<T> rebound(c.device,r,n,affine,mask,seed+77,rank3);
    Memory other(bytes + 1);
    auto moved = c;
    moved.workspace = bytes ? static_cast<char *>(other.base) + 1 : nullptr;
    f.run(c,a.fwd()); b.run(c,a.bwd());
    f.run(moved,rebound.fwd()); b.run(moved,rebound.bwd());
    sync(c);
    rebound.verify(eps);
    if (mask == 7 && affine == 3) {
      // Move the plan only after draining the old stream. Saved statistics
      // deliberately differ from those recomputed from x.
#ifdef LN_HOST
      moved.stream = &moved;
#else
      Stream second;
      moved.stream = second.value;
#endif
      f.run(moved,rebound.fwd());
      sync(moved);
      std::fill_n(rebound.m.initial.begin(),r,0.125f);
      std::fill_n(rebound.s.initial.begin(),r,0.375f);
      rebound.m.upload();
      rebound.s.upload();
      b.run(moved,rebound.bwd());
      sync(moved);
      rebound.verify(eps,true);
    }
  } else {
    f.run(c,a.fwd()); b.run(c,a.bwd());
    sync(c);
  }
  a.verify(eps);
}

template<class T> void small(const sdk::Registry &registry, Context c) {
  Case<T> too_wide(c.device,1,2049,3,7,8,false);
  require(!registry.can_prepare<F>(c,too_wide.fwd(),{},forward) &&
          !registry.can_prepare<B>(c,too_wide.bwd(),{},backward), "accepted width > 2048");
  Case<T> too_tall(c.device,8193,1,3,7,8,true);
  require(!registry.can_prepare<F>(c,too_tall.fwd(),{},forward) &&
          !registry.can_prepare<B>(c,too_tall.bwd(),too_tall.flags(),backward), "accepted rows > 8192");
  regression<T>(registry,c,8192,1,3,7,1.e-5,5,true);
  regression<T>(registry,c,9,8,3,7,1.e-5,1001,true);
  for (int mask=0; mask<8; ++mask)
    for (int affine=0; affine<4; ++affine)
      regression<T>(registry,c,17,67,affine,mask,1.e-5,17+mask,false);
  regression<T>(registry,c,1,2,0,7,1.e-5,1,false);
  regression<T>(registry,c,1,4,3,7,1.e-5,2,false);
  regression<T>(registry,c,3,1,3,7,1.e-5,14,true);
  regression<T>(registry,c,7,64,3,7,1.e-5,0,false);
  regression<T>(registry,c,9,65,0,7,0,2,true);
  regression<T>(registry,c,3,64,3,7,0,0,true);
  regression<T>(registry,c,205,72,0,4,1.e-6,35,true);
  regression<T>(registry,c,97,2047,1,2,1.e-5,35,true);
  regression<T>(registry,c,397,2048,3,7,1.e-5,22,true);
  regression<T>(registry,c,2,2048,2,7,1.e-6,5,true);
}

#ifndef LN_HOST
template<class Op>
void measure(const sdk::Registry &reg, const Context &ctx, const typename Op::Args &args,
             const typename Op::Attrs &attrs, Policy policy, std::string name) {
  auto base = reg.prepare_fixed<Op>(ctx,args,attrs);
  auto cand = reg.prepare<Op>(ctx,args,attrs,policy);
  const auto id = std::string("ascend.aclnn.") +
      (std::is_same_v<Op,F> ? "layer_norm_training:" : "layer_norm_backward:") + Op::hash;
  require(base.provider_id() == id && cand.provider_id() == policy.provider_id, "baseline or candidate changed");
  Memory scratch(std::max(base.workspace_size_in_bytes(),cand.workspace_size_in_bytes()));
  Context c = ctx;
  c.workspace = scratch.base;
  c.workspace_size_in_bytes = std::max(base.workspace_size_in_bytes(),cand.workspace_size_in_bytes());
  std::cout << "plans " << name << ' ' << base.provider_id() << ' ' << cand.provider_id()
            << " bytes=" << base.workspace_size_in_bytes() << ',' << cand.workspace_size_in_bytes() << '\n';
  auto once = [&](auto &plan) {
    const auto start = std::chrono::steady_clock::now();
    plan.run(c,args);
    sync(c);
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
  };
  for (int i=0; i<10; ++i) { once(base); once(cand); }
  std::vector<double> x(51), y(51);
  for (int i=0; i<51; ++i) {
    if (i%2) { y[i]=once(cand); x[i]=once(base); }
    else { x[i]=once(base); y[i]=once(cand); }
    std::cout << "raw_us " << name << ' ' << i << ' ' << x[i] << ' ' << y[i] << '\n';
  }
  std::sort(x.begin(),x.end()); std::sort(y.begin(),y.end());
  std::cout << "median_us " << name << ' ' << x[25] << ' ' << y[25]
            << " speedup=" << x[25]/y[25] << std::endl;
}

void benchmark(const sdk::Registry &reg, Context c, size_t r, size_t n) {
  Case<BFloat> a(c.device,r,n,3,7,5,true);
  const auto name = "bf16_1x"+std::to_string(r)+"x"+std::to_string(n);
  // Each producer must supply compatible FP32 statistics to either consumer.
  // Hold the controls fixed even if the assembly installs a selector.
  {
    auto base_f = reg.prepare_fixed<F>(c,a.fwd(),{1.e-6});
    auto base_b = reg.prepare_fixed<B>(c,a.bwd(),a.flags());
    auto rows_f = reg.prepare_fixed<F>(c,a.fwd(),{1.e-6},forward);
    auto rows_b = reg.prepare_fixed<B>(c,a.bwd(),a.flags(),backward);
    c.workspace_size_in_bytes = std::max({base_f.workspace_size_in_bytes(),base_b.workspace_size_in_bytes(),
                                         rows_f.workspace_size_in_bytes(),rows_b.workspace_size_in_bytes()});
    Memory scratch(c.workspace_size_in_bytes);
    c.workspace = scratch.base;
    for (auto *producer : {&base_f,&rows_f})
      for (auto *consumer : {&base_b,&rows_b}) {
        producer->run(c,a.fwd());
        consumer->run(c,a.bwd());
        sync(c);
        a.verify(1.e-6);
      }
    c.workspace = nullptr;
    c.workspace_size_in_bytes = 0;
  }
  measure<F>(reg,c,a.fwd(),{1.e-6},forward,name+"_forward");
  auto f = reg.prepare<F>(c,a.fwd(),{1.e-6},forward);
  f.run(c,a.fwd());
  sync(c);
  measure<B>(reg,c,a.bwd(),a.flags(),backward,name+"_backward");
}
#endif
} // namespace

#ifdef LN_HOST
#include "host/selection.h"
#endif

int main(int argc, char **argv) try {
  require(argc == 2, "pass device ordinal");
#ifdef LN_HOST
  Context c(Device(Device::Type::kAscend,0));
  c.stream = &c;
  const std::string test = argv[1];
  if (test == "online" || test == "reverse" || test == "disabled") {
    online(c,test != "disabled",test == "reverse");
    return 0;
  }
  sdk::Registry registry;
  sdk::register_assembled_providers(registry);
  registry.freeze();
#else
  Context c(select_device(std::stoi(argv[1])));
  Stream stream;
  c.stream = stream.value;
  const auto &registry = sdk::global_registry();
#endif
  small<float>(registry,c);
  small<Half>(registry,c);
  small<BFloat>(registry,c);
  std::cout << "PASS small cases, masks, rejection, rebind, saved statistics" << std::endl;
  for (auto rows : {1025,4096}) {
    const int n = rows == 1025 ? 1024 : 1152;
    regression<BFloat>(registry,c,rows,n,3,7,1.e-6,5,true);
    regression<Half>(registry,c,rows,n,3,7,1.e-6,5,true);
    regression<float>(registry,c,rows,n,3,7,1.e-6,5,true);
    std::cout << "PASS 1x" << rows << 'x' << n << std::endl;
  }
#ifndef LN_HOST
  benchmark(registry,c,1025,1024);
  benchmark(registry,c,4096,1152);
#endif
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
