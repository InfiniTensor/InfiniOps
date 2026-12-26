// Standalone installed-SDK test for the optional cambricon/bang/qk_rms_rope package.
#include "device.h"
#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using F = contracts::QkRmsRope;
using B = contracts::QkRmsRopeBackward;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t d = 256;
constexpr float eps = 1.e-6f;

Word pack(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  if (std::isnan(x)) return 0x7fc0;
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
float value(Word word) {
  std::uint32_t bits = std::uint32_t(word) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}
float rn(float x) { return value(pack(x)); }

struct Array {
  Buffer device;
  std::vector<Word> host;
  explicit Array(std::size_t n) : device((n + 2) * sizeof(Word)), host(n + 2, 0xc110) {}
  void put() { device.put(host); }
  Word *ptr(int off) { return static_cast<Word *>(device.data) + off; }
  void check_all() const { require(device.get<Word>() == host, "input or guard modified"); }
  void check_result() const {
    const auto result = device.get<Word>();
    for (std::size_t i = 0; i < host.size(); ++i)
      require(result[i] == host[i] ||
              (std::isnan(value(result[i])) && std::isnan(value(host[i]))), "wrong result or guard");
  }
};

struct Heads {
  std::size_t t, h, pitch;
  Array x, w, y, dy, dx, dw;
  Buffer r;
  Heads(std::size_t tokens, std::size_t heads, std::size_t step)
      : t(tokens), h(heads), pitch(step), x(t*h*step), w(d), y(t*h*d), dy(t*h*d),
        dx(t*h*d), dw(d), r((t*h+2)*sizeof(float)) {}

  void init(int off, bool special) {
    std::vector<float> stats(t*h+2, -2.f);
    r.put(stats);
    for (std::size_t j = 0; j < d; ++j)
      w.host[off+j] = pack(0.50390625f + (j % 5) / 16.f);
    // One nonzero per row and at most one per column for an exact FP32
    // projection and weight gradient, independent of the reduction tree.
    for (std::size_t row = 0; row < t*h; ++row) {
      for (std::size_t j = 0; j < d; ++j) {
        x.host[off+row*pitch+j] = row == j ? pack(0.250f + (j % 7) / 32.f) : 0;
        dy.host[off+row*d+j] = pack(0.25390625f + ((j+row+off) % 11) / 32.f);
      }
    }
    if (special) {
      x.host[off] = 0x7fc1;
      x.host[off+pitch+1] = 0x7f80;
      x.host[off+2*pitch+2] = 0xff80;
    }
    for (auto *a : {&x, &w, &y, &dy, &dx, &dw}) a->put();
  }

  void verify(int off, bool offset, bool grad, const Array &c, const Array &s, std::size_t rot) {
    x.check_all();
    w.check_all();
    dy.check_all();
    const auto stats = r.get<float>();
    require(stats[off+t*h] == -2.f && stats[off ? 0 : t*h+1] == -2.f, "stat guard");
    float dw_ref[d]{};
    for (std::size_t row = 0; row < t*h; ++row) {
      auto read = [&](std::size_t j) { return value(x.host[off+row*pitch+j]); };
      const float inv = stats[off+row];
      double squares = 0;
      for (std::size_t j = 0; j < d; ++j) squares += double(read(j))*read(j);
      const double ref = 1. / std::sqrt(squares / d + eps);
      require((std::isnan(ref) && std::isnan(inv)) ||
              std::abs(ref-inv) <= std::abs(ref)*2.e-7, "wrong inverse RMS");
      const auto phase = off + row / h * rot, base = off + row * d;
      auto affine = [&](std::size_t j) {
        float u = read(j)*inv, weight = value(w.host[off+j]);
        return rn(offset ? u*(1.f+weight) : rn(u)*weight);
      };
      float p[d], dot = 0;
      for (std::size_t j = 0; j < d; ++j) {
        float a = affine(j), g = value(dy.host[base+j]);
        if (j < rot) {
          const auto other = (j+rot/2) % rot;
          float sign = j < rot/2 ? -1.f : 1.f;
          a = rn(a*value(c.host[phase+j])) + rn(sign*affine(other)*value(s.host[phase+j]));
          g = rn(rn(g*value(c.host[phase+j])) -
                 sign*rn(value(dy.host[base+other])*value(s.host[phase+other])));
        }
        y.host[base+j] = pack(a);
        float u = read(j)*inv, weight = value(w.host[off+j]);
        p[j] = offset ? g*(1.f+weight) : rn(g*weight);
        dot += p[j]*u;
        dw_ref[j] += g*(offset ? u : rn(u));
      }
      for (std::size_t j = 0; j < d; ++j)
        dx.host[base+j] = pack(inv*(p[j] - (read(j)*inv)*(dot/d)));
    }
    if (grad)
      for (std::size_t j = 0; j < d; ++j) dw.host[off+j] = pack(dw_ref[j]);
    y.check_result();
    dx.check_result();
    dw.check_result();
  }
};

struct Case {
  std::size_t t, rot;
  Heads q, k;
  Array c, s;
  Case(std::size_t tokens, std::size_t r)
      : t(tokens), rot(r), q(t, r == 64 ? 24 : 8, r == 64 ? 2*d : d),
        k(t, 4, d), c(t*r), s(t*r) {}

  F::Args args(Device dev, int off) {
    auto input = [&](Heads &a) {
      return Tensor(a.x.ptr(off), {t,a.h,d}, bf, dev,
                    {Tensor::Stride(a.h*a.pitch), Tensor::Stride(a.pitch), 1});
    };
    auto stat = [&](Heads &a) {
      return Tensor(static_cast<float *>(a.r.data)+off, {t,a.h}, DataType::kFloat32, dev);
    };
    return {input(q), input(k), Tensor(q.w.ptr(off), {d}, bf, dev), Tensor(k.w.ptr(off), {d}, bf, dev),
            Tensor(c.ptr(off), {t,rot}, bf, dev), Tensor(s.ptr(off), {t,rot}, bf, dev),
            Tensor(q.y.ptr(off), {t,q.h,d}, bf, dev), Tensor(k.y.ptr(off), {t,k.h,d}, bf, dev),
            stat(q), stat(k)};
  }
  B::Args gradients(Device dev, int off, unsigned mask) {
    auto a = args(dev, off);
    return {Tensor(q.dy.ptr(off), {t,q.h,d}, bf, dev), Tensor(k.dy.ptr(off), {t,k.h,d}, bf, dev),
            a.q,a.k,a.wq,a.wk,a.cos,a.sin,a.rq,a.rk,
            Tensor(q.dx.ptr(off), {t,q.h,d}, bf, dev), Tensor(k.dx.ptr(off), {t,k.h,d}, bf, dev),
            mask & 1 ? std::optional<Tensor>(Tensor(q.dw.ptr(off), {d}, bf, dev)) : std::nullopt,
            mask & 2 ? std::optional<Tensor>(Tensor(k.dw.ptr(off), {d}, bf, dev)) : std::nullopt};
  }
};

// The same cotangents can arrive in two independent physical layouts.
// Keep the guard words and compare every output with the dense call.
void check_transposed(Case &sample, Context ctx, int off, const B::Attrs &attrs) {
  auto &q = sample.q;
  auto &k = sample.k;
  auto g = sample.gradients(ctx.device, off, 3);
  auto transpose = [&](Heads &side) {
    const auto dense = side.dy.host;
    for (std::size_t t = 0; t < sample.t; ++t)
      for (std::size_t h = 0; h < side.h; ++h)
        for (std::size_t j = 0; j < d; ++j)
          side.dy.host[off+(h*sample.t+t)*d+j] = dense[off+(t*side.h+h)*d+j];
    side.dy.put();
    return Tensor(side.dy.ptr(off), {sample.t,side.h,d}, bf, ctx.device,
                  {Tensor::Stride(d), Tensor::Stride(sample.t*d), 1});
  };
  auto check_layout = [&](const Tensor &dq, const Tensor &dk) {
    B::Args args{dq,dk,g.q,g.k,g.wq,g.wk,g.cos,g.sin,g.rq,g.rk,g.dq,g.dk,g.dwq,g.dwk};
    auto plan = sdk::global_registry().prepare<B>(ctx,args,attrs);
    for (auto *a : {&q.dx,&k.dx,&q.dw,&k.dw}) {
      std::vector<Word> blank(a->host.size(), 0xc110);
      a->device.put(blank);
    }
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    plan.call(ctx,args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    for (auto *a : {&q.dx,&k.dx,&q.dw,&k.dw}) a->check_result();
    q.dy.check_all();
    k.dy.check_all();
  };
  auto tq = transpose(q);
  check_layout(tq, g.dko);
  auto tk = transpose(k);
  check_layout(tq, tk);
}

void run(Device dev, std::size_t t, std::size_t r, int mode, unsigned mask) {
  const auto &reg = sdk::global_registry();
  Case first(t,r), second(t,r);
  Queue one, two;
  Context ctx(dev);
  ctx.stream = one.value;
  const auto rotary = std::int64_t(r == d && mode ? 0 : r);
  F::Attrs fv{eps,mode,rotary};
  B::Attrs bv{eps,mode,rotary};
  auto a = first.args(dev, 0);
  auto f = reg.prepare<F>(ctx, a, fv);
  auto b = reg.prepare<B>(ctx, first.gradients(dev,0,mask), bv);
  require(!reg.can_prepare<F>(ctx,a,{eps,mode,63}), "odd R");
  require(!reg.can_prepare<F>(ctx,a,{eps,2,rotary}), "mode");
  require(!reg.can_prepare<F>(ctx,a,{std::numeric_limits<float>::infinity(),mode,rotary}), "eps");
  Buffer scratch(b.workspace_size_in_bytes());
  require(f.workspace_size_in_bytes() == 0 && (!mask == !scratch.bytes), "unexpected workspace");
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  for (int off : {0,1}) {
    auto &sample = off ? second : first;
    ctx.stream = off ? two.value : one.value;
    auto x = sample.args(dev,off);
    auto g = sample.gradients(dev,off,mask);
    auto invalid = ctx;
    invalid.stream = nullptr;
    require(!f.run_if_supported(invalid,x,fv) && !b.run_if_supported(invalid,g,bv), "null stream");
    Context wrong(Device(Device::Type::kCambricon, 1));
    wrong.stream = ctx.stream;
    require(!f.run_if_supported(wrong,x,fv) && !b.run_if_supported(wrong,g,bv),
            "queue bound to wrong logical device");
    F::Args alias{x.q,x.k,x.wq,x.wk,x.cos,x.sin,x.q,x.ko,x.rq,x.rk};
    require(!f.run_if_supported(ctx,alias,fv), "aliased output");
    B::Args bad{g.dqo,g.dko,g.q,g.k,g.wq,g.wk,g.cos,g.sin,g.rq,g.rk,g.dqo,g.dk,g.dwq,g.dwk};
    require(!b.run_if_supported(ctx,bad,bv), "aliased gradient");
    F::Args missing{x.q,x.k,Tensor(nullptr,{d},bf,dev),x.wk,x.cos,x.sin,x.qo,x.ko,x.rq,x.rk};
    require(!f.run_if_supported(ctx,missing,fv), "null weight");
    if (mask) {
      invalid = ctx;
      --invalid.workspace_size_in_bytes;
      require(!b.run_if_supported(invalid,g,bv), "short workspace");
      invalid = ctx;
      invalid.workspace = const_cast<void *>(g.dq.data());
      bool rejected = false;
      try {
        b.run(invalid, g);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "workspace overlaps gradient");
    }

    sample.q.init(off, off && mask == 3);
    sample.k.init(off, off && mask == 3);
    for (std::size_t i = 0; i < t*r; ++i) {
      // Reordered, repeated positions. Unequal halves expose use of the
      // destination sine in place of the source sine in the adjoint.
      auto pos = (i/r*7 + off) % 17;
      sample.c.host[off+i] = pack(0.75390625f + ((i%r+pos)%5)/32.f);
      sample.s.host[off+i] = pack((i%r < r/2 ? 0.126953125f : 0.37890625f) + pos/64.f);
    }
    sample.c.put();
    sample.s.put();
    check(cnrtQueueSync(one.value));
    check(cnrtQueueSync(two.value));
    f.call(ctx,x);
    b.call(ctx,g);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    sample.c.check_all();
    sample.s.check_all();
    sample.q.verify(off,mode,mask&1,sample.c,sample.s,r);
    sample.k.verify(off,mode,mask&2,sample.c,sample.s,r);
    if (mask == 3) check_transposed(sample, ctx, off, bv);
  }
  std::cout << f.provider_id() << " " << b.provider_id() << " t=" << t << " R=" << r
            << " mode=" << mode << " mask=" << mask << " scratch=" << scratch.bytes << std::endl;
}
} // namespace

int main() try {
  use_isolated_card();
  Device dev(Device::Type::kCambricon, 0);
  infini::rt::set_runtime_device_type(dev.type());
  for (unsigned mask = 0; mask < 4; ++mask) {
    for (int mode : {0,1}) {
      run(dev, mask ? 139 : 1, 64, mode, mask);
      run(dev, mask ? 289 : 63, 256, mode, mask);
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
