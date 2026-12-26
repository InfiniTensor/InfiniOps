#include "fixture.h"

#ifdef TRACE_CNNL_LN
void verify_trace(unsigned, void *);
#endif

namespace {
using namespace ln_test;
#ifdef TRACE_CNNL_LN
unsigned calls = 0;
#endif

void exact(std::size_t r, std::size_t w, std::size_t batch, bool automatic, bool standalone) {
  const auto &reg = sdk::global_registry();
  Queue q, other;
  Context c = context(q);
  Data original(r, w), shifted(r, w);
  auto a = original.forward(0, batch);
  auto b = original.backward(a, 0);
  F::Attrs attrs{0.75};
  auto f = reg.prepare<F>(c, a, attrs, cnnl);
  auto g = reg.prepare<B>(c, b, {});
  auto selected = reg.prepare_for<F>(c, a, attrs, sdk::Use::Cached, standalone ? cnnl : Policy{});
  const bool hit = standalone || (automatic && (w == 1024 || w == 1152 || w == 4096));
  require(selected.provider_id() == (hit ? cnnl : bang).provider_id, "automatic route mismatch");
  if (!standalone) {
    for (auto use : {sdk::Use::Immediate, sdk::Use::Retained}) {
      auto route = reg.prepare_for<F>(c, a, attrs, use);
      require(route.provider_id() == selected.provider_id(), "route depends on use");
    }
    require(!reg.try_automatic<F>(c, a, attrs, sdk::Use::Cached, true), "capture");
  }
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
    (hit ? selected : f).run(c, a);
    workspace(c, gs);
    g.run(c, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(c.stream)));
#ifdef TRACE_CNNL_LN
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

// Two equal members of each pair have opposite upstream gradients.
// Both row corrections vanish exactly. Neither saved statistic may be
// rounded to BF16 en route to the existing backward provider.
void precision() {
  constexpr std::size_t w = 1024;
  constexpr double fraction = 2.0 / w;
  constexpr double m = 1.0 + fraction;
  const double s = 1.0 / std::sqrt(0.25 + fraction * (1.0 - fraction));
  Data d(1, w);
  auto a = d.forward(0);
  auto b = d.backward(a, 0);
  Queue q;
  auto c = context(q);
  auto f = sdk::global_registry().prepare<F>(c, a, {0.25}, cnnl);
  auto g = sdk::global_registry().prepare<B>(c, b, {});
  Buffer work(std::max(f.workspace_size_in_bytes(), g.workspace_size_in_bytes()));
  workspace(c, work);
  std::vector<Word> x(w + 2, rounded(1)), dy(x), scale(x), bias(w + 2, 0);
  x[0] = x[1] = rounded(2);
  for (std::size_t j = 0; j < w; j += 2) dy[j] = rounded(-1);
  d.x.put(x); d.dy.put(dy); d.weight.put(scale); d.bias.put(bias);
  f.run(c, a);
  g.run(c, b);
  check(cnrtQueueSync(q.value));
#ifdef TRACE_CNNL_LN
  verify_trace(++calls, c.stream);
#endif
  const float mean = d.mean.get<float>()[0], inv = d.inv.get<float>()[0];
  require(mean == m && std::abs(inv - s) < 2.e-5, "statistics vs population reference");
  require(mean != decode(rounded(mean)) && inv != decode(rounded(inv)), "BF16 statistics");
  const auto y = d.y.get<Word>(), dx = d.dx.get<Word>();
  const auto dw = d.dw.get<Word>(), db = d.db.get<Word>();
  for (std::size_t j = 0; j < w; ++j) {
    const auto h = (decode(x[j]) - m) * s;
    const auto grad = decode(dy[j]);
    require(y[j] == rounded(h) && dx[j] == rounded(grad * s) &&
            dw[j] == rounded(grad * h) && db[j] == dy[j], "FP32 handoff");
  }
  std::cout << "PASS non-BF16 statistics mean=" << mean << " rstd=" << inv << std::endl;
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
    } catch (const std::invalid_argument &) {
      return;
    }
    require(false, "unexpectedly accepted invalid binding");
  };
  auto null_stream = c;
  null_stream.stream = nullptr;
  reject(null_stream, a, 1.e-5, cnnl);
  reject(null_stream, a, 1.e-5, {});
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
  auto weight_only = a;
  weight_only.bias.reset();
  fallback(weight_only, 1.e-5);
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

int main(int argc, char **argv) {
  ln_test::identify();
  ln_test::require(argc == 1 || (argc == 2 &&
      (!std::strcmp(argv[1], "--only") || !std::strcmp(argv[1], "--off"))), "invalid mode");
  const bool automatic = argc == 1;
  const bool standalone = argc == 2 && !std::strcmp(argv[1], "--only");
  if (!standalone) negatives();
  precision();
  exact(577, 1024, 1, automatic, standalone);
  exact(1025, 1024, 1, automatic, standalone);
  exact(4096, 1152, 1, automatic, standalone);
  exact(512, 1024, 2, automatic, standalone);
  exact(256, 4096, 0, automatic, standalone);
  exact(256, 4096, 1, automatic, standalone);
  exact(127, 1024, 1, automatic, standalone);
  exact(1, 1024, 0, automatic, standalone);
  exact(1, 1152, 0, automatic, standalone);
  exact(1, 4096, 0, automatic, standalone);
  exact(1, 4, 0, automatic, standalone);
}
