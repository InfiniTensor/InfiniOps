#include "scalar_reference.h"

#include <iostream>

namespace {
using namespace adam_test;

void bindings(const sdk::Registry &reg, Context ctx, const Policy &policy, size_t tail) {
  std::vector<size_t> lengths(33, 1028);
  lengths.back() = tail;
  State old(lengths);
  old.upload();
  const Adam::Attrs attrs{0.5, 0., 0., 1., 0.25};
  auto plan = reg.prepare<Adam>(ctx, old.bind(ctx, 8), attrs, policy);
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan");
  Stream second;
  for (size_t off : {8, 1}) {
    State live(lengths);
    auto other = ctx;
    other.stream = second.value;
    sync(other);
    sync(ctx);
    for (size_t j = 0; j < lengths.size(); ++j)
      live.t.host[j] = j == 32 ? std::numeric_limits<std::int64_t>::max() - 1 : j;
    for (size_t i = off; i < off + live.n; ++i) {
      live.g.host[i] = bf16(i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f);
      live.w.host[i] = float(int(i % 97) - 48) * 0.03125f + 0x1.000002p-2f;
      live.m.host[i] = -1;
      live.v.host[i] = 2;
    }
    live.upload();
    for (int alias : {1, 2, 3, 4})
      require(!plan.run_if_supported(ctx, live.bind(ctx, off, alias), attrs), "accepted alias");
    auto a = live.bind(ctx, off);
    require(!plan.run_if_supported(other, a, attrs), "accepted another stream");
    sync(other);
    auto unequal = a;
    unequal.param.pop_back();
    require(!plan.run_if_supported(ctx, unequal, attrs), "unequal lists");
    auto empty = a;
    empty.grad.pop_back();
    empty.grad.push_back(Tensor(live.g.at(off), {0}, DataType::kBFloat16, ctx.device));
    require(!plan.run_if_supported(ctx, empty, attrs), "empty gradient");
    auto absent = a;
    absent.master.pop_back();
    absent.master.push_back(Tensor(nullptr, {1, tail}, DataType::kFloat32, ctx.device));
    require(!plan.run_if_supported(ctx, absent, attrs), "absent master");
    auto missing = ctx;
    missing.stream = nullptr;
    require(!plan.run_if_supported(missing, a, attrs), "missing stream");
    auto changed = attrs;
    changed.wd = 0;
    require(!plan.run_if_supported(ctx, a, changed), "stale coefficient");
    changed.beta1 = std::nextafter(1., 0.);
    require(!reg.can_prepare<Adam>(ctx, a, changed, policy), "rounded beta");
    sync(ctx);
    live.verify();
    plan.call(ctx, a);
    sync(ctx);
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

// The op19 cancellation case needs a wider rate. Reject it before any write.
void cancellation(const sdk::Registry &reg, Context ctx, const Policy &policy, size_t n) {
  State s({n});
  s.t.host[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    s.g.host[i] = 0;
    s.w.host[i] = 0x1.8p127f;
    s.m.host[i] = 0x1.8p-126f;
    s.v.host[i] = 0;
  }
  s.upload();
  const auto a = s.bind(ctx, 0);
  require(!reg.can_prepare<Adam>(ctx, a, {0x1.8p127, .5, .5, 0x1p-126, 0.}, policy),
          "unrepresentable FP32 rate accepted");
  sync(ctx);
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
  sync(ctx);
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
  s.t.host[0] = 0; s.t.host[1] = 62; s.t.host[2] = 1023; s.t.host[3] = 1000000;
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
    sync(ctx);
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
    sync(ctx);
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
// Use small masters to make rounding of each intermediate observable in the
// final answer. Test values on both sides of the coefficient-table boundary.
void staged(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  const std::vector<size_t> sizes(8, 4097);
  State expected(sizes), live(sizes);
  constexpr int64_t steps[] = {0, 1, 6, 63, 64, 1023, 1000000, INT64_MAX - 1};
  for (size_t j = 0; j < sizes.size(); ++j)
    live.t.host[j] = expected.t.host[j] = steps[j];
  for (size_t i = 0; i < live.n; ++i) {
    expected.g.host[i] = live.g.host[i] = bf16((int(i % 127) - 63) / 128.f);
    expected.m.host[i] = live.m.host[i] = (int(i % 107) - 53) / 64.f;
    expected.v.host[i] = live.v.host[i] = (int(i % 103) + 1) / 128.f;
    expected.w.host[i] = live.w.host[i] = (int(i % 131) - 65) * 1e-6f;
  }
  expected.upload();
  live.upload();
  const Adam::Attrs attrs{1e-5, .9, .999, 1e-8, .01};
  reference::update(ctx, expected, attrs);
  auto args = live.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, args, attrs, policy);
  require(plan.run_if_supported(ctx, args, attrs), "unexpected runtime miss");
  sync(ctx);
  live.t.host = expected.t.host;
  live.w.host = expected.w.host;
  live.m.host = expected.m.host;
  live.v.host = expected.v.host;
  live.p.host = expected.p.host;
  live.verify();
  std::cout << "PASS bitwise ACLNN chain, steps 1,2,7,64,65,1024,1000001,INT64_MAX" << std::endl;
}

// Submit alternating bindings without draining the stream between calls.
// This detects stale pointer packs and counter races hidden by per-step D2H.
void queued(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  constexpr int rounds = 35;
  const std::vector<size_t> lengths{1, 10240, 10241, 32769};
  State left(lengths), right(lengths);
  auto prepare = [&](State &s, size_t off, float sign) {
    for (size_t j = 0; j < lengths.size(); ++j)
      s.t.host[j] = j == 3 ? INT64_MAX - rounds : j * 32;
    for (size_t i = off; i < off + s.n; ++i) {
      s.g.host[i] = bf16(sign);
      s.w.host[i] = 1.f;
      s.m.host[i] = s.v.host[i] = 0.f;
    }
    s.upload();
    for (size_t j = 0; j < lengths.size(); ++j) s.t.host[j] += rounds;
    for (size_t i = off; i < off + s.n; ++i) {
      s.w.host[i] -= .25f * sign * rounds;
      s.p.host[i] = bf16(s.w.host[i]);
      s.m.host[i] = sign;
      s.v.host[i] = 1.f;
    }
    return s.bind(ctx, off);
  };
  const auto a = prepare(left, 0, 1.f);
  const auto b = prepare(right, 1, -1.f);
  auto plan = reg.prepare<Adam>(ctx, a, {.5, 0., 0., 1., 0.}, policy);
  sync(ctx);
  for (int i = 0; i < rounds; ++i) {
    plan.call(ctx, a);
    plan.call(ctx, b);
  }
  sync(ctx);
  left.verify();
  right.verify();
  std::cout << "PASS 70 queued alternating bindings, one final sync" << std::endl;
}

void ownership(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State state({17});
  state.upload();
  auto args = state.bind(ctx, 0);
  auto invalid = args;
  invalid.grad.clear();
  invalid.grad.emplace_back(state.g.at(0), Tensor::Shape{17}, DataType::kBFloat16, ctx.device,
                            Tensor::Strides{2});
  require(!reg.can_prepare<Adam>(ctx, invalid, {}, policy), "noncontiguous gradient");
  require(!reg.can_prepare<Adam>(ctx, {}, {}, policy), "empty lists");
  auto plan = reg.prepare<Adam>(ctx, args, {}, policy);
  sync(ctx);
  aclrtContext original = nullptr, second = nullptr;
  require(aclrtGetCurrentContext(&original) == ACL_SUCCESS && original, "get context");
  require(aclrtCreateContext(&second, 0) == ACL_SUCCESS && second != original, "new context");
  Context other(ctx.device);
  require(aclrtCreateStream(&other.stream) == ACL_SUCCESS, "foreign stream");
  sync(other);
  require(!reg.can_prepare<Adam>(ctx, args, {}, policy), "accepted foreign original stream");
  require(!plan.run_if_supported(ctx, args, {}), "accepted foreign context on reuse");
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "switch back");
  require(!reg.can_prepare<Adam>(other, args, {}, policy), "accepted foreign second stream");
  require(aclrtSetCurrentContext(second) == ACL_SUCCESS, "return to second");
  require(aclrtDestroyStream(other.stream) == ACL_SUCCESS, "destroy foreign stream");
  require(aclrtDestroyContext(second) == ACL_SUCCESS, "destroy second context");
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "restore context");
  sync(ctx);
  state.verify();
  std::cout << "PASS same-device cross-context rejection, empty lists and strides" << std::endl;
}
} // namespace

int main() {
  using namespace adam_test;
  Context ctx(isolate());
  Stream stream;
  ctx.stream = stream.value;
  const auto &reg = sdk::global_registry();
  const Policy policy{};
  for (size_t tail : {1, 2559, 2560, 2561, 32769, 65536}) bindings(reg, ctx, policy, tail);
  ownership(reg, ctx, policy);
  queued(reg, ctx, policy);
  staged(reg, ctx, policy);
  bias(reg, ctx, policy);
  std::cout << "PASS bias" << std::endl;
  specials(reg, ctx, policy);
  ordinary(reg, ctx, policy);
  for (size_t n : {1, 257, 1025, 4096, 4097, 32769}) cancellation(reg, ctx, policy, n);
  std::cout << "PASS Ascend AdamW, bias, NaN, infinity, ties and 6 cancellation guards" << std::endl;
}
