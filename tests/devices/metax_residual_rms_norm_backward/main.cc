#include "fixture.h"
#include "pair.h"

namespace {
void exercise(const sdk::Registry &reg, Context ctx, size_t t, size_t d,
              int mode, bool add, bool weight, size_t padding = 0) {
  const size_t pitch = d + padding;
  Storage<Bits> dy(t*d), ds(t*d), sum(t*pitch), w(d), dx(t*d), skip(t*d), dw(d);
  Storage<float> r(t);
  auto args = [&](size_t shift) {
    Op::Args a{Tensor(dy.ptr(shift), {t,d}, bf, ctx.device), {},
               Tensor(sum.ptr(shift), {t,d}, bf, ctx.device, {long(pitch),1}),
               Tensor(w.ptr(shift), {d}, bf, ctx.device),
               Tensor(r.ptr(shift), {t}, DataType::kFloat32, ctx.device),
               Tensor(dx.ptr(shift), {t,d}, bf, ctx.device),
               Tensor(skip.ptr(shift), {t,d}, bf, ctx.device), {}};
    if (add) a.dsum.emplace(Tensor(ds.ptr(shift), {t,d}, bf, ctx.device));
    if (weight) a.dw.emplace(Tensor(dw.ptr(shift), {d}, bf, ctx.device));
    return a;
  };
  auto a = args(1);
  const Op::Attrs attrs{1.e-6f, mode};
  if ((d > 128 && d != 2560 && d != 4096) || t > 1024) {
    require(bool(Op::validate(ctx, a, attrs, true)), "boundary metadata");
    require(!reg.can_prepare<Op>(ctx, a, attrs, {id}), "unsupported shape");
    std::cout << "REJECT " << t << "x" << d << std::endl;
    return;
  }

  require(bool(reg.can_prepare<Op>(ctx, a, attrs, {original_id})) == (d != 2560), "original scope");
  require(t <= d, "sparse probe dimensions");
  // Sparse dy gives an exact projection and at most one dW term per
  // column. Multipliers near one expose both BF16 rounding boundaries.
  auto expected = dx.host, shared = dx.host, gamma = dw.host;
  if (weight) std::fill_n(gamma.begin() + 1, d, 0);
  std::fill_n(dy.host.begin() + 1, t*d, 0);
  for (size_t j = 0; j < d; ++j) w.host[1+j] = round_bf(mode ? .0078125f : 1.0078125f);
  size_t witnesses = 0;
  for (size_t i = 0; i < t; ++i) {
    const float inv = r.host[1+i] = 1.0078125f;
    const float g = 1.0078125f;
    dy.host[1+i*d+i] = round_bf(g);
    const float p = mode ? g * (1.f + fp(w.host[1+i])) : fp(round_bf(g * fp(w.host[1+i])));
    const float u = g * inv;
    const float mean = (u * p) / float(d);
    if (weight) gamma[1+i] = round_bf(g * (mode ? u : fp(round_bf(u))));
    for (size_t j = 0; j < d; ++j) {
      const auto k = 1+i*d+j;
      const float x = i == j ? g : float(int(j%9)-4) * .25f;
      sum.host[1+i*pitch+j] = round_bf(x);
      ds.host[k] = round_bf(i == j ? -1.0234375f : .000244140625f);
      const float raw = inv * ((i == j ? p : 0.f) - mean * (x * inv));
      const Bits norm = round_bf(raw);
      shared[k] = round_bf(fp(norm) + fp(dy.host[k]));
      expected[k] = add ? round_bf(fp(norm) + fp(ds.host[k])) : norm;
      if (add && expected[k] != round_bf(raw + fp(ds.host[k]))) ++witnesses;
    }
  }
  require(d != 4096 || !add || witnesses, "rounding counterexample");
  for (auto *b : {&dy, &ds, &sum, &w, &dx, &skip, &dw}) b->upload();
  r.upload();
  auto plan = reg.prepare<Op>(ctx, args(0), attrs, {id});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "explicit plan");
  Stream other;
  ctx.stream = other.value;
  launches = 0;
  auto reject = [&](const Op::Args &bad) {
    require(!plan.run_if_supported(ctx, bad, attrs) && !launches, "unsafe binding");
  };
  reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,a.dx,a.dw});
  reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dy,a.dskip,a.dw});
  reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,a.sum,a.dw});
  Op::Args shifted{a.dy,a.dsum,a.sum,a.w,a.r,a.dx,Tensor(dx.ptr(0), {t,d}, bf, ctx.device),a.dw};
  if (t*d > 1) reject(shifted);
  else require(bool(Op::validate(ctx, shifted, attrs, true)), "adjacent singletons");
  if (add) {
    reject({a.dy,a.dsum,a.sum,a.w,a.r,*a.dsum,a.dskip,a.dw});
    reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,*a.dsum,a.dw});
    reject({a.dy,{},a.sum,a.w,a.r,a.dx,a.dskip,a.dw});
  }
  if (weight) {
    reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,a.dskip,a.w});
    reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,a.dskip,Tensor(skip.ptr(), {d}, bf, ctx.device)});
    reject({a.dy,a.dsum,a.sum,a.w,a.r,a.dx,a.dskip,{}});
  }
  stale = true;
  reject(a);
  stale = false;
  auto empty = ctx;
  empty.stream = nullptr;
  require(!plan.run_if_supported(empty, a, attrs) && !launches, "missing stream");
  require(!reg.can_prepare<Op>(ctx, a, {0.f, mode}, {id}), "epsilon");
  require(!reg.can_prepare<Op>(ctx, a, {1.e-6f, 2}, {id}), "mode");
  require(dx.read() == dx.host && skip.read() == skip.host && dw.read() == dw.host, "reject wrote");
  if (t == 403 && weight && add) {
    for (unsigned failure : {1u, 2u}) {
      fail_at = failure;
      launches = 0;
      bool threw = false;
      try { plan.run_if_supported(ctx, a, attrs); }
      catch (const std::runtime_error &) { threw = true; }
      fail_at = 0;
      require(threw && launches == failure && mcGetLastError() == mcSuccess, "submission failure");
      check(mcStreamSynchronize(other.value));
      require(dw.read() == dw.host, "failed dW write");
      if (failure == 1)
        require(dx.read() == dx.host && skip.read() == skip.host, "failed dual write");
      else
        require(dx.read() == expected && skip.read() == expected, "first submission");
    }
    launches = 0;
  }
  plan.run(ctx, a);
  check(mcStreamSynchronize(other.value));
  require(launches == 1u + weight && last_stream == other.value, "stream or count");
  require(dx.read() == expected && skip.read() == expected, "dual output bits");
  require(dw.read() == gamma, "weight bits or absent write");
  if (d != 2560) {
    auto original = reg.prepare<Op>(ctx, a, attrs, {original_id});
    original.run(ctx, a);
    check(mcStreamSynchronize(other.value));
    require(dx.read() == expected && skip.read() == expected && dw.read() == gamma, "original rows");
  }
  if (add) {
    // Read-only aliasing is legal on a rebound plan.
    plan.run(ctx, {a.dy,a.dy,a.sum,a.w,a.r,a.dx,a.dskip,a.dw});
    check(mcStreamSynchronize(other.value));
    const auto y = dx.read();
    require(y == shared && y == skip.read(), "shared reads");
    require(dw.read() == gamma, "dsum changed dW");
  }
  for (auto *b : {&dy, &ds, &sum, &w}) require(b->read() == b->host, "mutated BF16 input");
  require(r.read() == r.host, "mutated inverse");
  std::cout << "PASS " << t << "x" << d << " mode=" << mode << " dsum=" << add
            << " dw=" << weight << " rounding=" << witnesses << std::endl;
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
  require(!reg.has_default(Op::key, Device::Type::kMetax), "unexpected default");
  require(!reg.has_default(Forward::key, Device::Type::kMetax), "unexpected forward default");
  for (int mode : {0, 1})
    for (size_t width : {1, 7, 127, 128, 2560, 4096})
      pair_test(reg, ctx, width, mode);
  exercise(reg, ctx, 1025, 4096, 0, true, true);
  for (size_t d : {129, 2559, 2561, 4095, 4097}) exercise(reg, ctx, 2, d, 0, false, false);
  for (int mode : {0, 1})
    for (bool add : {false, true})
      for (bool weight : {false, true}) {
        for (size_t d : {1, 4, 7, 8, 31, 32, 127, 128})
          exercise(reg, ctx, std::min<size_t>(d, 33), d, mode, add, weight, 3);
        for (size_t t : {1, 316, 403, 1024}) exercise(reg, ctx, t, 2560, mode, add, weight, t == 403 ? 17 : 0);
        for (size_t t : {1, 17, 403, 1024}) exercise(reg, ctx, t, 4096, mode, add, weight, t == 403 ? 17 : 0);
      }
}
