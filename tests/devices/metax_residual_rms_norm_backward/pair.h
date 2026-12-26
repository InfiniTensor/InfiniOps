#pragma once
#include "fixture.h"
#include <infini/ops/contracts/residual_rms_norm.h>
#include <limits>

namespace {
using Forward = contracts::ResidualRmsNorm;
const std::string forward_id = "metax_maca.metax.normalization.residual_rms_norm.rows";

void pair_test(const sdk::Registry &reg, Context ctx, size_t d, int mode) {
  const size_t l = std::min<size_t>(7, d), n = l * d;
  Storage<Bits> x(n), skip(n), w(d), sum(n), y(n), dy(n), ds(n), dx(n), dskip(n), dw(d);
  Storage<float> r(l);
  auto args = [&](size_t shift) {
    return Forward::Args{Tensor(x.ptr(shift), {l,d}, bf, ctx.device),
                         Tensor(skip.ptr(shift), {l,d}, bf, ctx.device),
                         Tensor(w.ptr(shift), {d}, bf, ctx.device),
                         Tensor(sum.ptr(shift), {l,d}, bf, ctx.device),
                         Tensor(y.ptr(shift), {l,d}, bf, ctx.device),
                         Tensor(r.ptr(shift), {l}, DataType::kFloat32, ctx.device)};
  };
  auto a = args(1);
  const Forward::Attrs attrs{1.e-6f, mode};
  auto back = Op::Args{Tensor(dy.ptr(), {l,d}, bf, ctx.device), Tensor(ds.ptr(), {l,d}, bf, ctx.device),
                       a.sum, a.w, a.r, Tensor(dx.ptr(), {l,d}, bf, ctx.device),
                       Tensor(dskip.ptr(), {l,d}, bf, ctx.device), Tensor(dw.ptr(), {d}, bf, ctx.device)};
  auto sums = sum.host, output = y.host, gradient = dx.host, gamma = dw.host;
  std::fill_n(gamma.begin() + 1, d, 0);
  for (size_t j = 0; j < d; ++j) w.host[1+j] = round_bf(mode ? .0078125f : 1.0078125f);
  for (size_t i = 0; i < n; ++i) {
    // Alternate even and odd half-way sums. The rounded sum also feeds r.
    x.host[1+i] = Bits(0x3f80 + i % 19);
    skip.host[1+i] = round_bf(1.f / 256);
    sums[1+i] = round_bf(fp(x.host[1+i]) + fp(skip.host[1+i]));
    dy.host[1+i] = round_bf(i % d == i / d ? 1.0078125f : 0.f);
    ds.host[1+i] = round_bf(.000244140625f);
  }
  for (auto *b : {&x, &skip, &w, &sum, &y, &dy, &ds, &dx, &dskip, &dw}) b->upload();
  r.upload();
  auto f = reg.prepare<Forward>(ctx, args(0), attrs, {forward_id});
  auto b = reg.prepare<Op>(ctx, back, {attrs.eps, mode}, {id});
  require(f.provider_id() == forward_id && !f.workspace_size_in_bytes(), "forward plan");
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  Stream other;
  ctx.stream = other.value;
  launches = 0;
  auto reject = [&](const Forward::Args &bad) {
    require(!f.run_if_supported(ctx, bad, attrs) && !launches, "invalid forward binding");
  };
  reject({a.x,a.skip,a.w,a.x,a.y,a.r});
  reject({a.x,a.skip,a.w,a.sum,a.sum,a.r});
  if (n > 1) reject({a.x,a.skip,a.w,a.sum,args(0).sum,a.r});
  reject({a.x,Tensor(nullptr,{l,d},bf,ctx.device),a.w,a.sum,a.y,a.r});
  const Forward::Args fp32{a.x,Tensor(skip.ptr(0),{l,d},DataType::kFloat32,ctx.device),a.w,a.sum,a.y,a.r};
  require(!reg.can_prepare<Forward>(ctx, fp32, attrs, {forward_id}), "FP32 residual");
  auto zero = Tensor(nullptr, {0,d}, bf, ctx.device);
  const Forward::Args empty{zero,zero,a.w,zero,zero,Tensor(nullptr,{0},DataType::kFloat32,ctx.device)};
  require(!reg.can_prepare<Forward>(ctx, empty, attrs, {forward_id}), "zero rows");
  require(!b.run_if_supported(ctx, {back.dy,back.dsum,back.sum,back.w,back.r,
                                   Tensor(nullptr,{l,d},bf,ctx.device),back.dskip,back.dw},
                              {attrs.eps, mode}) && !launches, "null dx");
  for (float eps : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    require(!reg.can_prepare<Forward>(ctx, a, {eps,mode}, {forward_id}), "invalid epsilon");
  require(!reg.can_prepare<Forward>(ctx, a, {attrs.eps,2}, {forward_id}), "invalid mode");
  auto missing = ctx;
  missing.stream = nullptr;
  require(!f.run_if_supported(missing,a,attrs) && !launches, "missing stream");
  if (d == 2560 && mode == 1) {
    mcCtx_t original{}, foreign{}, popped{}, owner{};
    mcDevice_t device;
    check(mcCtxGetCurrent(&original));
    check(mcDeviceGet(&device, 0));
    check(mcCtxCreate(&foreign, 0, device));
    mcStream_t stream{};
    check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    check(mcCtxPopCurrent(&popped));
    check(mcStreamGetCtx(stream, &owner));
    require(original && original != foreign && popped == foreign && owner == foreign, "foreign setup");
    auto bad = ctx;
    bad.stream = stream;
    require(!reg.can_prepare<Forward>(bad, a, attrs, {forward_id}) &&
            !reg.can_prepare<Op>(bad, back, {attrs.eps, mode}, {id}) &&
            !f.run_if_supported(bad, a, attrs) &&
            !b.run_if_supported(bad, back, {attrs.eps, mode}) && !launches, "foreign stream");
    check(mcCtxPushCurrent(foreign));
    check(mcStreamDestroy(stream));
    check(mcCtxPopCurrent(&popped));
    check(mcCtxDestroy(foreign));
  }
  stale = true;
  reject(a);
  stale = false;
  require(sum.read() == sum.host && y.read() == y.host && r.read() == r.host, "reject wrote forward");
  f.run(ctx, a);
  b.run(ctx, back);
  check(mcStreamSynchronize(other.value));
  require(launches == 3 && last_stream == other.value, "paired launches");
  require(sum.read() == sums, "BF16 residual ties");
  const auto saved = r.read();
  require(saved.front() == r.host.front() && saved.back() == r.host.back(), "stats guard");
  for (size_t i = 0; i < l; ++i) {
    double squares = 0.;
    for (size_t j = 0; j < d; ++j) {
      const double v = fp(sums[1+i*d+j]);
      squares += v * v;
    }
    const float inv = saved[1+i];
    require(std::abs(inv - 1. / std::sqrt(squares / d + attrs.eps)) < 2.e-7, "inverse RMS");
    // Diagonal dy makes both reductions single-term. Use the saved statistic.
    const float g = fp(dy.host[1+i*d+i]), wi = fp(w.host[1+i]);
    const float p = mode ? g * (1.f + wi) : fp(round_bf(g * wi));
    const float u = fp(sums[1+i*d+i]) * inv;
    const float mean = (u * p) / d;
    gamma[1+i] = round_bf(g * (mode ? u : fp(round_bf(u))));
    for (size_t j = 0; j < d; ++j) {
      const auto k = 1+i*d+j;
      const float z = fp(sums[k]) * inv, weight = fp(w.host[1+j]);
      output[k] = round_bf(mode ? z * (1.f + weight) : fp(round_bf(z)) * weight);
      // MACA contracts the projection subtraction, as in the standalone
      // backward kernel. For d=1 a split multiply can cross a BF16 tie.
      const Bits normalized = round_bf(inv * std::fma(-z, mean, j == i ? p : 0.f));
      gradient[k] = round_bf(fp(normalized) + fp(ds.host[k]));
    }
  }
  require(y.read() == output, "affine bits");
  require(dx.read() == gradient && dskip.read() == gradient && dw.read() == gamma, "paired gradients");
  for (auto *v : {&x, &skip, &w, &dy, &ds}) require(v->read() == v->host, "mutated input");
  // Rebind all tensors to aligned addresses. An infinity cancellation
  // in Add yields its canonical NaN while the affine uses RMS rounding.
  x.host[0] = 0x7f80;
  skip.host[0] = 0xff80;
  x.upload();
  skip.upload();
  auto aligned = args(0);
  f.run(ctx, aligned);
  check(mcStreamSynchronize(other.value));
  require(sum.read()[0] == 0x7fff && std::isnan(r.read()[0]) && y.read()[0] == 0x7fc0,
          "nonfinite residual and statistics");
  Op::Args special{back.dy,back.dsum,aligned.sum,aligned.w,aligned.r,back.dx,back.dskip,back.dw};
  b.run(ctx, special);
  check(mcStreamSynchronize(other.value));
  require(dx.read()[1] == 0x7fff && dskip.read()[1] == 0x7fff && dw.read()[1] == 0x7fc0,
          "nonfinite paired gradients");
  if (d != 2560) {
    auto original = reg.prepare<Op>(ctx, special, {attrs.eps, mode}, {original_id});
    original.run(ctx, special);
    check(mcStreamSynchronize(other.value));
    require(dx.read()[1] == 0x7fc0 && dskip.read()[1] == 0x7fc0, "original NaN payload");
  }
  std::cout << "PAIR " << l << "x" << d << " mode=" << mode << std::endl;
}
} // namespace
