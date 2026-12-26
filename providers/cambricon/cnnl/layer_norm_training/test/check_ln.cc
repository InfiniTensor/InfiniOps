#include "fixture.h"

#ifdef TRACE_CNNL_LN
void verify_trace(unsigned, void *);
#endif

namespace {
using namespace ln_test;

void exact(std::size_t r, std::size_t w, std::size_t batch, bool automatic) {
  const auto &reg = sdk::global_registry();
  Queue q, other;
  Context c = context(q);
  Data original(r, w), shifted(r, w);
  auto a = original.forward(0, batch);
  auto b = original.backward(a, 0);
  F::Attrs attrs{0.75};
  auto f = reg.prepare<F>(c, a, attrs, cnnl);
  auto g = reg.prepare<B>(c, b, {});
  auto selected = reg.prepare_for<F>(c, a, attrs, sdk::Use::Cached);
  const bool hit = automatic && r >= 128 && (w == 1024 || w == 1152);
  require(selected.provider_id() == (hit ? cnnl : bang).provider_id, "automatic route mismatch");
  require(f.provider_id() == cnnl.provider_id && !f.capture_safe(), "explicit CNNL route");
  require(g.provider_id().find("cambricon.cnnl.layer_norm_backward:") == 0, "backward route");
  Buffer fs(f.workspace_size_in_bytes()), gs(g.workspace_size_in_bytes());
  for (int off : {0, 1}) {
    Data &d = off ? shifted : original;
    c.stream = off ? other.value : q.value;
    auto a = d.forward(off, batch);
    auto b = d.backward(a, off);
    std::vector<Word> x(d.n + 2, 0x5555), dy(x), scale(w + 2, rounded(2)), bias(w + 2, rounded(1));
    std::vector<Word> y(x), dx(x), dw(w + 2, 0x5555), db(dw);
    std::vector<float> m(r + 2, -71), s(m);
    d.y.put(y); d.dx.put(dx); d.dw.put(dw); d.db.put(db);
    d.mean.put(m); d.inv.put(s);
    // The four-element sign patterns are orthogonal. Population variance
    // is 1/4, so epsilon 3/4 makes both the saved inverse and dX exact.
    for (std::size_t i = 0; i < r; ++i) {
      m[i + off] = int(i % 7) - 3;
      s[i + off] = 1;
      for (std::size_t j = 0; j < w; ++j) {
        const auto k = i * w + j + off;
        const float h = (j & 1) ? 0.5f : -0.5f;
        const float v = (j & 2) ? 1.f : -1.f;
        x[k] = rounded(m[i + off] + h);
        dy[k] = rounded(v);
        y[k] = rounded(h * 2 + 1);
        dx[k] = rounded(2 * v);
        dw[j + off] = rounded(v * h * r);
        db[j + off] = rounded(v * r);
      }
    }
    d.x.put(x); d.dy.put(dy); d.weight.put(scale); d.bias.put(bias);
    workspace(c, fs);
    f.run(c, a);
    workspace(c, gs);
    g.run(c, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(c.stream)));
#ifdef TRACE_CNNL_LN
    static unsigned calls = 0;
    verify_trace(++calls, c.stream);
#endif
    require(d.mean.get<float>() == m && d.inv.get<float>() == s, "saved FP32 statistics");
    require(d.y.get<Word>() == y && d.dx.get<Word>() == dx, "output or dX");
    require(d.dw.get<Word>() == dw && d.db.get<Word>() == db, "affine gradients");
    require(d.x.get<Word>() == x && d.dy.get<Word>() == dy &&
            d.weight.get<Word>() == scale && d.bias.get<Word>() == bias, "modified input");
    std::cout << "PASS " << r << "x" << w << " batch=" << batch << " off=" << off
              << " fw=" << fs.bytes << " bw=" << gs.bytes << " auto=" << selected.provider_id()
              << " f=" << f.provider_id() << " b=" << g.provider_id() << std::endl;
  }
}

void negatives() {
  const auto &reg = sdk::global_registry();
  Queue q;
  auto c = context(q);
  Data d(128, 1024);
  auto a = d.forward(0);
  auto reject = [&](Context ctx, const F::Args &args, double eps, Policy route) {
    try {
      (void)reg.prepare<F>(ctx, args, {eps}, route);
    } catch (const std::exception &) {
      return;
    }
    require(false, "unexpectedly accepted invalid binding");
  };
  auto null_stream = c;
  null_stream.stream = nullptr;
  reject(null_stream, a, 1.e-5, cnnl);
  reject(c, a, 0, cnnl);
  reject(c, a, -1, {});
  reject(c, {a.input, a.weight, a.bias, a.input, a.mean, a.rstd}, 1.e-5, cnnl);
  reject(c, {a.input, a.weight, a.bias, a.out, a.mean, a.mean}, 1.e-5, {});
  Tensor padded(d.x.data, {1, 128, 1024}, bf, dev, {131200, 1025, 1});
  reject(c, {padded, a.weight, a.bias, a.out, a.mean, a.rstd}, 1.e-5, {});
  auto fallback = [&](const F::Args &args, double eps) {
    require(reg.prepare<F>(c, args, {eps}).provider_id() == bang.provider_id, "fallback");
  };
  fallback(a, 0);
  auto partial = a;
  partial.weight.reset();
  fallback(partial, 1.e-5);
  partial.bias.reset();
  fallback(partial, 1.e-5);
  auto plan = reg.prepare<F>(c, a, {1.e-5}, cnnl);
  try {
    plan.run(c, {a.input, a.weight, a.bias, a.input, a.mean, a.rstd});
  } catch (const std::invalid_argument &) {
    std::cout << "PASS negative, rebind and fallback" << std::endl;
    return;
  }
  require(false, "accepted alias on rebind");
}
} // namespace

int main(int argc, char **) {
  ln_test::identify();
  const bool automatic = argc == 1;
  negatives();
  exact(577, 1024, 1, automatic);
  exact(1025, 1024, 1, automatic);
  exact(4096, 1152, 1, automatic);
  exact(512, 1024, 2, automatic);
  exact(256, 4096, 0, automatic);
  exact(1, 4, 0, automatic);
}
