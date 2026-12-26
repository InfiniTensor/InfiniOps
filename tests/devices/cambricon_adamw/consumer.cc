#include "state.h"

#include <iostream>
#include <random>

namespace {
using namespace adam_test;

constexpr char fused_id[] = "cambricon_bang.cambricon.optimizer.multi_tensor_adamw_cast.fused";

void bindings(const sdk::Registry &reg, Context ctx, const Policy &policy, size_t tail) {
  std::vector<size_t> lengths(33, 1028);
  lengths.back() = tail;
  State old(lengths);
  old.upload();
  const Adam::Attrs attrs{0.5, 0., 0., 1., 0.25};
  // Exercise the bridge's reusable plan path without repeating a live update.
  const auto use = policy.provider_id.empty() ? sdk::Use::Cached : sdk::Use::Retained;
  auto plan = reg.prepare_for<Adam>(ctx, old.bind(ctx, 8), attrs, use, policy);
  require(plan.provider_id() == fused_id, "unexpected AdamW provider");
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan");
  Queue second;
  for (size_t off : {8, 1}) {
    State live(lengths);
    if (off == 1) ctx.stream = second.value;
    for (size_t j = 0; j < lengths.size(); ++j)
      live.t.host[j] = j == 32 ? std::numeric_limits<std::int64_t>::max() - 1 : j;
    live.t.host[31] = (std::int64_t(1) << 32) - 1;
    for (size_t i = off; i < off + live.n; ++i) {
      live.g.host[i] = bf16(i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f);
      live.w.host[i] = float(int(i % 97) - 48) * 0.03125f + 0x1.000002p-2f;
      live.m.host[i] = -1;
      live.v.host[i] = 2;
    }
    live.upload();
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    for (int alias : {1, 2, 3, 4})
      require(!plan.run_if_supported(ctx, live.bind(ctx, off, alias), attrs), "accepted alias");
    auto a = live.bind(ctx, off);
    auto missing = ctx;
    missing.stream = nullptr;
    require(!plan.run_if_supported(missing, a, attrs), "missing stream");
    auto wrong = Context(Device(Device::Type::kCambricon, 1));
    wrong.stream = ctx.stream;
    require(!plan.run_if_supported(wrong, a, attrs), "wrong device");
    auto bad = a;
    bad.param.pop_back();
    require(!plan.run_if_supported(ctx, bad, attrs), "missing parameter");
    bad.param.push_back(a.param.back());
    bad.m.pop_back();
    bad.m.push_back(Tensor(nullptr, {tail}, DataType::kFloat32, ctx.device));
    require(!plan.run_if_supported(ctx, bad, attrs), "null buffer");
    bad.m.pop_back();
    bad.m.push_back(a.m.back());
    bad.grad.pop_back();
    bad.grad.push_back(Tensor(live.g.at(off), {0}, DataType::kBFloat16, ctx.device));
    require(!reg.can_prepare<Adam>(ctx, bad, attrs, policy), "empty gradient");
    require(!reg.can_prepare<Adam>(ctx, {}, attrs, policy), "empty lists");
    auto changed = attrs;
    changed.wd = 0;
    require(!plan.run_if_supported(ctx, a, changed), "stale coefficient");
    changed.beta1 = 1.;
    require(!reg.can_prepare<Adam>(ctx, a, changed, policy), "invalid beta");
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    live.verify();
    plan.call(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    for (size_t j = 0; j < lengths.size(); ++j) ++live.t.host[j];
    for (size_t i = off; i < off + live.n; ++i) {
      const float grad = i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f;
      live.m.host[i] = grad;
      live.v.host[i] = grad * grad;
      // Decay rounds before subtraction. A zero gradient still decays.
      live.w.host[i] = .875f * live.w.host[i] - .25f * grad;
      live.p.host[i] = bf16(live.w.host[i]);
    }
    live.verify();
    old.verify();
  }
  std::cout << plan.provider_id() << " independent steps, aliases, stream, rebind, tail=" << tail << std::endl;
}

void extreme(const sdk::Registry &reg, Context ctx, const Policy &policy, size_t n,
             const Adam::Attrs &attrs, float w, float m, float v, float g) {
  State s({n});
  s.t.host[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    s.g.host[i] = bf16(g);
    s.w.host[i] = w;
    s.m.host[i] = m;
    s.v.host[i] = v;
  }
  s.upload();
  const auto args = s.bind(ctx, 0);
  reg.prepare<Adam>(ctx, args, attrs, policy).call(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  s.t.host[0] = 1;
  const double a = 1. - attrs.beta1, b = 1. - attrs.beta2;
  const double first = attrs.beta1 * m + a * g;
  const double second = attrs.beta2 * v + b * g * g;
  const double next = w - attrs.lr * first / a / (std::sqrt(second / b) + attrs.eps);
  for (size_t i = 0; i < n; ++i) {
    s.w.host[i] = float(next);
    s.m.host[i] = float(first);
    s.v.host[i] = float(second);
    s.p.host[i] = bf16(float(next));
  }
  s.verify();
}

// 1 - float(1 - 3*2^-26) is 2^-24, not the supplied coefficient.
// Its product with 2^26 is 4 instead of 3, even with a zero gradient.
void small_coefficients(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  extreme(reg, ctx, policy, 1, {1., 0x1.8p-25, .999, 1., 0.}, 0, 0x1p26f, 0, 0);
  for (double beta : {0x1p-26, 0x1p-25, 0x1.8p-25, 0x1.4p-24, 0x1.8p-20, .1, .25, .9}) {
    State s({3, 8193});
    s.t.host[0] = 0;
    s.t.host[1] = 64;
    for (size_t i = 0; i < s.n; ++i) {
      s.g.host[i] = bf16(0.f);
      s.m.host[i] = i % 3 == 0 ? 0x1p26f : i % 3 == 1 ? -0x1p26f : 0.f;
      s.w.host[i] = s.v.host[i] = 0.f;
    }
    s.upload();
    const auto a = s.bind(ctx, 0);
    const Adam::Attrs attrs{1., beta, .999, 1., 0.};
    reg.prepare<Adam>(ctx, a, attrs, policy).run(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    ++s.t.host[0];
    ++s.t.host[1];
    const auto w = s.w.buffer.get<float>();
    const auto p = s.p.buffer.get<Bits>();
    for (size_t i = 0; i < s.n; ++i) {
      const auto t = s.t.host[i < s.sizes[0] ? 0 : 1];
      const double first = beta * s.m.host[i];
      const double next = s.w.host[i] - first / (1. - std::pow(beta, t));
      s.m.host[i] = float(first);
      require(std::abs(w[i] - next) <= 2e-6 + 3e-6 * std::abs(next) &&
              p[i] == bf16(float(next)), "small beta weight or BF16");
    }
    s.g.verify("zero gradient");
    s.m.verify("first moment coefficient");
    s.v.verify("zero second moment");
    s.t.verify("small beta steps");
  }
  std::cout << "PASS small beta first moment, weight and BF16" << std::endl;
}

void extremes(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  for (size_t n : {1, 257, 1025, 4096, 4097, 32769})
    extreme(reg, ctx, policy, n, {0x1.8p127, .5, .5, 0x1p-126, 0.},
            0x1.8p127f, 0x1.8p-126f, 0, 0);
  constexpr size_t n = 32769;
  extreme(reg, ctx, policy, n, {1, .5, .9375, 1, 0}, 0, 0, 0, 0x1p65f);
  extreme(reg, ctx, policy, n, {0x1p127, .5, .9375, 1, 0}, 1, 0, 0, 0);
  extreme(reg, ctx, policy, n, {0x1p-50, .5, .5, 0x1p-148, 0}, 0, 0x1p-100f, 0, 0);
  extreme(reg, ctx, policy, n, {1, 0x1p-150, .5, 0x1p-23, 0}, 0, 0x1p127f, 0, 0);
  extreme(reg, ctx, policy, n, {1, .5, 0x1p-150, 0x1p-20, 0}, 0, 1, 0x1p126f, 0);
  extreme(reg, ctx, policy, n, {1, 0, 1 - 0x1p-24, 0x1p-63, 0}, 0, 0, 0, 0x1p-63f);
  extreme(reg, ctx, policy, n, {1, 0, .999, 0x1p-63, 0}, 0, 0, 0, 0x1p-71f);
  extreme(reg, ctx, policy, n, {1, 0, .999, 0x1p-62, 0}, 0, 0, 0, 0x1p-71f);
  extreme(reg, ctx, policy, n, {0x1p24, 0x1p-60, .5, 0x1p-126, 0}, 0, 0x1p-90f, 0, 0);
}

// A single exceptional lane must not change its neighbors or be lost to
// padding. Exercise the last lane in a full tile and the final partial tile.
void sparse(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  const size_t n = 64 * 8192 + 3;
  State s({n});
  s.t.host[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    s.g.host[i] = bf16(1.f);
    s.m.host[i] = s.v.host[i] = s.w.host[i] = 0.f;
  }
  s.g.host[8191] = bf16(0x1p65f);
  s.g.host[8192] = bf16(-0x1p65f);
  s.g.host[n - 1] = bf16(0x1p-71f);
  s.upload();
  auto args = s.bind(ctx, 0);
  const Adam::Attrs attrs{1., 0., 1. - 0x1p-10, 0x1p-63, 0.};
  reg.prepare<Adam>(ctx, args, attrs, policy).run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  for (size_t i = 0; i < n; ++i) {
    const double g = i == 8191 ? 0x1p65 : i == 8192 ? -0x1p65 : i == n - 1 ? 0x1p-71 : 1.;
    s.m.host[i] = float(g);
    s.v.host[i] = float(0x1p-10 * g * g);
    s.w.host[i] = float(-g / (std::abs(g) + attrs.eps));
    s.p.host[i] = bf16(s.w.host[i]);
  }
  ++s.t.host[0];
  s.verify();
}

void specials(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State s({8, 65536});
  const Bits gradients[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x3f80, 0xbf80, 0};
  for (size_t i = 0; i < s.n; ++i) {
    s.g.host[i] = gradients[i % 8];
    s.m.host[i] = s.v.host[i] = 0;
    s.w.host[i] = i % 8 == 7 ? 0x1.03p0f : 0x1.01p0f;
  }
  s.t.host[0] = 0;
  s.t.host[1] = 8;
  s.upload();
  const auto a = s.bind(ctx, 0);
  reg.prepare<Adam>(ctx, a, {.5, 0., 0., 1., 0.}, policy).call(ctx, a);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  s.g.verify("special gradient");
  ++s.t.host[0]; ++s.t.host[1];
  s.t.verify("special step");
  s.w.read(); s.m.read(); s.v.read(); s.p.read();
  for (size_t i = 0; i < s.n; ++i) {
    size_t j = i % 8;
    if (j == 2 || j == 3 || j == 4) {
      require(std::isnan(s.w.host[i]) && s.p.host[i] == 0x7fc0, "NaN writeback");
      if (j == 4) require(std::isnan(s.m.host[i]) && std::isnan(s.v.host[i]), "NaN state");
      else require(s.m.host[i] == (j == 2 ? INFINITY : -INFINITY) && s.v.host[i] == INFINITY,
                   "infinite state");
    } else {
      const float g = j == 5 ? 1.f : j == 6 ? -1.f : 0.f;
      const float w = (j == 7 ? 0x1.03p0f : 0x1.01p0f) - .25f * g;
      require(s.m.host[i] == g && s.v.host[i] == g * g && s.w.host[i] == w &&
              s.p.host[i] == bf16(w), "finite state or tie");
    }
  }
  for (size_t i = s.n; i < s.n + 16; ++i)
    require(s.w.host[i] == 37 && s.p.host[i] == 37 && s.m.host[i] == 37 && s.v.host[i] == 37,
            "special guard");
}

// Independent FP64 recurrence with FP32 persistent state, including a
// real all-zero shard and distinct, nonzero initial counter values.
void ordinary(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  constexpr size_t n = 131072;
  State s({n, n, n, n});
  const Adam::Attrs attrs{.001, .9, .999, 1e-8, .01};
  const auto a = s.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, attrs, policy);
  for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = j * 7;
  for (size_t i = 0; i < s.n; ++i) {
    s.w.host[i] = (int(i % 131) - 65) / 47.f;
    s.m.host[i] = (int(i % 107) - 53) / 64.f;
    s.v.host[i] = (int(i % 103) + 1) / 128.f;
  }
  auto w = s.w.host, m = s.m.host, v = s.v.host;
  s.upload();
  auto close = [](float got, double expected) {
    return std::abs(got - expected) <= 2e-6 + 3e-6 * std::abs(expected);
  };
  for (int k = 0; k < 6; ++k) {
    auto gradient = [k](size_t i) {
      return i < n ? 0.f : (int((i + k * 31) % 127) - 63) / 128.f;
    };
    for (size_t i = 0; i < s.n; ++i) s.g.host[i] = bf16(gradient(i));
    s.g.upload();
    plan.call(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    s.g.verify("changed gradient");
    s.w.read(); s.m.read(); s.v.read(); s.p.read();
    for (size_t j = 0; j < s.sizes.size(); ++j) {
      const auto t = ++s.t.host[j];
      const double correction = 1. - std::pow(attrs.beta1, t);
      const double scale = std::sqrt(1. - std::pow(attrs.beta2, t));
      for (size_t i = j * n; i < (j + 1) * n; ++i) {
        const double g = gradient(i);
        const double first = attrs.beta1 * m[i] + (1. - attrs.beta1) * g;
        const double second = attrs.beta2 * v[i] + (1. - attrs.beta2) * g * g;
        const double next = (1. - attrs.lr * attrs.wd) * w[i] -
                            attrs.lr * first / correction / (std::sqrt(second) / scale + attrs.eps);
        require(close(s.m.host[i], first) && close(s.v.host[i], second) &&
                close(s.w.host[i], next) && s.p.host[i] == bf16(s.w.host[i]), "FP64 recurrence");
        m[i] = float(first); v[i] = float(second); w[i] = float(next);
      }
    }
    s.t.verify("independent counters");
    for (size_t i = s.n; i < s.n + 16; ++i)
      require(s.w.host[i] == 37 && s.p.host[i] == 37 && s.m.host[i] == 37 && s.v.host[i] == 37,
              "ordinary guard");
  }
  std::cout << plan.provider_id() << " PASS FP64 recurrence 4 x 131072 x 6" << std::endl;
}

// Independent stock AdamW recurrence. A power-of-two denominator isolates
// the lerp roundings and the host-double step rate from sqrt accuracy.
void trajectory(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State s({1, 127, 4095, 4096, 8193});
  const Adam::Attrs attrs{1e-3, .9, 0., .125, .01};
  const auto a = s.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, attrs, policy);
  const std::int64_t start[] = {32, 0, 0, 1024, 1024};
  for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = start[j];
  for (size_t i = 0; i < s.n; ++i) {
    s.m.host[i] = s.v.host[i] = 0;
    s.w.host[i] = (int(i % 29) - 14) * 0x1p-13f;
  }
  s.upload();
  std::mt19937 rng(1937);
  std::vector<float> gradients(s.n);
  for (int k = 0; k < 64; ++k) {
    for (auto &g : gradients) g = (rng() & 1) ? .125f : -.125f;
    auto grad = [&](size_t i) { return gradients[i]; };
    for (size_t i = 0; i < s.n; ++i) s.g.host[i] = bf16(grad(i));
    s.g.upload();
    plan.run(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    size_t i = 0;
    for (size_t j = 0; j < s.sizes.size(); ++j) {
      const double t = ++s.t.host[j];
      const float rate = float(attrs.lr / (1. - std::pow(attrs.beta1, t)));
      for (size_t end = i + s.sizes[j]; i < end; ++i) {
        // Volatile boundaries keep the host oracle independent of FMA flags.
        volatile float scaled = (grad(i) - s.m.host[i]) * float(1. - attrs.beta1);
        s.m.host[i] += scaled;
        s.v.host[i] = grad(i) * grad(i);
        volatile float delta = (s.m.host[i] / .25f) * rate;
        volatile float decayed = s.w.host[i] * float(1. - attrs.lr * attrs.wd);
        s.w.host[i] = decayed - delta;
        s.p.host[i] = bf16(s.w.host[i]);
      }
    }
    s.verify();
  }
  std::cout << "PASS bitwise AdamW trajectory, 64 randomized gradients" << std::endl;
}

// 0.1f * (27/64 + 3/64) rounds to exactly 3/64. Recomputing the
// expanded moment in binary64 would perturb an otherwise zero master.
void cancellation(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State s({1});
  s.t.host[0] = 2;
  s.g.host[0] = bf16(27.f / 64);
  s.m.host[0] = -3.f / 64;
  s.w.host[0] = s.v.host[0] = 0.f;
  s.upload();
  auto args = s.bind(ctx, 0);
  const Adam::Attrs attrs{1e-6, .9, .999, 1e-8, .01};
  reg.prepare<Adam>(ctx, args, attrs, policy).run(ctx, args);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  s.t.host[0] = 3;
  s.m.host[0] = 0.f;
  s.v.host[0] = float(1. - attrs.beta2) * ((27.f / 64) * (27.f / 64));
  s.p.host[0] = bf16(0.f);
  s.verify();
  std::cout << "PASS exact lerp cancellation" << std::endl;
}

// Exercise both lerp branches, including lanes where grad - m overflows
// but the weighted sum is finite. The second call consumes the rounded
// persistent moments (in particular an infinite second moment).
void exceptional_moments(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  constexpr float x = 0x1.fep127f;
  const float grad[] = {-x, x, INFINITY, -INFINITY, 0, 0, NAN, 1, INFINITY, -INFINITY, x};
  const float moment[] = {x, -x, 0, 0, INFINITY, -INFINITY, 0, NAN, INFINITY, INFINITY, x};
  auto same = [](float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); };
  constexpr size_t cases = sizeof(grad) / sizeof(*grad);
  for (double beta : {.9, .25, .5, 0.}) {
    size_t failures = 0;
    State s({65, 8193, 1});
    const Adam::Attrs attrs{.125, beta, .999, 1e-8, 0.};
    s.t.host[0] = 0;
    s.t.host[1] = 32;
    s.t.host[2] = 1024;
    for (size_t i = 0; i < s.n; ++i) {
      s.g.host[i] = bf16(0);
      s.w.host[i] = 1;
      s.m.host[i] = s.v.host[i] = 0;
    }
    const auto args = s.bind(ctx, 0);
    auto plan = reg.prepare<Adam>(ctx, args, attrs, policy);
    const std::vector<size_t> lanes = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 64, 65, 66, 67,
                                       68, 69, 70, 71, 72, 73, 74, 75, s.n - 2, s.n - 1};
    for (size_t j = 0; j < lanes.size(); ++j)
      s.m.host[lanes[j]] = moment[j % cases];
    s.upload();
    for (int k = 0; k < 2; ++k) {
      for (size_t j = 0; j < lanes.size(); ++j)
        s.g.host[lanes[j]] = bf16(k ? 0.f : grad[j % cases]);
      s.g.upload();
      plan.run(ctx, args);
      check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
      for (size_t i = 0; i < s.sizes.size(); ++i) ++s.t.host[i];
      s.t.verify("extreme step");
      s.g.verify("extreme gradient");
      const auto w = s.w.buffer.get<float>(), m = s.m.buffer.get<float>(), v = s.v.buffer.get<float>();
      const auto p = s.p.buffer.get<Bits>();
      size_t j = 0;
      for (size_t i = 0; i < s.n; ++i) {
        const auto t = s.t.host[i < 65 ? 0 : i < s.n - 1 ? 1 : 2];
        const double g = j < lanes.size() && lanes[j] == i ? grad[j++ % cases] : 0.;
        const double value = k ? 0. : g;
        const double first = beta * s.m.host[i] + (1. - beta) * value;
        const double second = attrs.beta2 * s.v.host[i] + (1. - attrs.beta2) * value * value;
        const double denom = std::sqrt(second / (1. - std::pow(attrs.beta2, t))) + attrs.eps;
        const double next = s.w.host[i] - attrs.lr * first / (1. - std::pow(beta, t)) / denom;
        s.w.host[i] = float(next);
        s.m.host[i] = float(first);
        s.v.host[i] = float(second);
        if (!same(w[i], float(next)) || !same(m[i], float(first)) ||
            !same(v[i], float(second)) || p[i] != bf16(float(next))) {
          if (failures++ < 20)
            std::fprintf(stderr, "beta=%g step=%lld lane=%zu w=%a/%a m=%a/%a v=%a/%a BF=%x/%x\n",
                         beta, (long long)t, i, w[i], float(next), m[i], float(first),
                         v[i], float(second), unsigned(p[i]), unsigned(bf16(float(next))));
        }
      }
    }
    require(!failures, "exceptional AdamW moments");
  }
  std::cout << "PASS overflow, infinity, NaN, resumed steps and BF16 writeback" << std::endl;
}

void bias(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State s({2, 1});
  s.g.host[0] = bf16(1); s.g.host[1] = bf16(-1); s.g.host[2] = 0;
  s.w.host[0] = 1; s.w.host[1] = -2; s.w.host[2] = 8;
  s.t.host[0] = 0; s.t.host[1] = 3;
  for (int i = 0; i < 3; ++i) s.m.host[i] = s.v.host[i] = 0;
  s.upload();
  const auto a = s.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, {.5, .5, .75, 1., 0.}, policy);
  for (int step = 1; step <= 2; ++step) {
    plan.call(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    ++s.t.host[0]; ++s.t.host[1];
    for (int i = 0; i < 2; ++i) {
      const float g = i ? -1.f : 1.f;
      s.m.host[i] = .5f * s.m.host[i] + .5f * g;
      s.v.host[i] = .75f * s.v.host[i] + .25f;
      s.w.host[i] -= .25f * g;
    }
    for (int i = 0; i < 3; ++i) s.p.host[i] = bf16(s.w.host[i]);
    s.verify();
  }
}
} // namespace

int main(int argc, char **argv) try {
  using namespace adam_test;
  const bool implicit = argc == 2 && std::strcmp(argv[1], "--require-default") == 0;
  require(argc == 1 || implicit, "usage: cambricon_adamw [--require-default]");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  if (const char *expected = std::getenv("EXPECTED_UUID")) {
    cnrtDeviceProp_t prop{};
    check(cnrtGetDeviceProperties(&prop, 0));
    char uuid[33]{};
    for (int i = 0; i < 16; ++i)
      std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(prop.uuid.uuid[i]) & 255);
    std::cout << "logical 0 UUID " << uuid << std::endl;
    require(std::strcmp(uuid, expected) == 0, "visible UUID mismatch");
  }
  Context ctx(Device(Device::Type::kCambricon, 0));
  Queue stream;
  ctx.stream = stream.value;
  const auto &reg = sdk::global_registry();
  if (implicit) {
    require(reg.has_default(Adam::key, ctx.device.type()) &&
                reg.default_id<Adam>(ctx.device.type()) == fused_id,
            "missing Cambricon AdamW training default");
  }
  const Policy policy{implicit ? "" : fused_id};
  for (size_t tail : {1, 63, 64, 65, 4095, 4096, 4097, 8191, 8192, 8193, 32769, 65536, 262147})
    bindings(reg, ctx, policy, tail);
  exceptional_moments(reg, ctx, policy);
  small_coefficients(reg, ctx, policy);
  trajectory(reg, ctx, policy);
  cancellation(reg, ctx, policy);
  bias(reg, ctx, policy);
  specials(reg, ctx, policy);
  ordinary(reg, ctx, policy);
  extremes(reg, ctx, policy);
  sparse(reg, ctx, policy);
  std::cout << "PASS Cambricon AdamW bias, NaN, infinity, ties, 15 extreme updates and sparse tails" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
