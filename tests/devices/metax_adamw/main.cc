#include "state.h"

#include <iostream>

namespace {
using namespace adam_test;

void bindings(const sdk::Registry &reg, Context ctx, size_t tail) {
  std::vector<size_t> lengths(33, 1028);
  lengths.back() = tail;
  State old(lengths);
  old.upload();
  const Adam::Attrs attrs{0.5, 0., 0., 1., 0.25};
  auto plan = reg.prepare<Adam>(ctx, old.bind(ctx, 8), attrs);
  require(plan.provider_id() == std::string("metax.maca.multi_tensor_adamw_cast:") + Adam::hash,
          "unexpected provider");
  require(plan.workspace_size_in_bytes() == (tail <= 4096 ? 0 : 512) && !plan.capture_safe(), "plan");
  Stream second;
  for (size_t off : {8, 1}) {
    State live(lengths);
    if (off == 1) ctx.stream = second.value;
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
    if (plan.workspace_size_in_bytes()) {
      auto bad = ctx;
      bad.workspace_size_in_bytes = 511;
      require(!plan.run_if_supported(bad, a, attrs), "short workspace");
      bad.workspace_size_in_bytes = 512;
      bad.workspace = live.m.at(off);
      require(!plan.run_if_supported(bad, a, attrs), "overlapping workspace");
      bad.workspace = static_cast<char *>(ctx.workspace) + 1;
      require(!plan.run_if_supported(bad, a, attrs), "misaligned workspace");
      bad.workspace = nullptr;
      require(!plan.run_if_supported(bad, a, attrs), "missing workspace");
    }
    auto missing = ctx;
    missing.stream = nullptr;
    require(!plan.run_if_supported(missing, a, attrs), "missing stream");
    auto changed = attrs;
    changed.wd = 0;
    require(!plan.run_if_supported(ctx, a, changed), "stale coefficient");
    changed.beta1 = std::nextafter(1., 0.);
    require(!reg.can_prepare<Adam>(ctx, a, changed), "rounded beta");
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    live.verify();
    plan.call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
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

// Formerly narrowed the update to infinity before a finite subtraction.
// Exercise the all-short path separately from mixed and tiled batches.
void cancellation(const sdk::Registry &reg, Context ctx, size_t n) {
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
  reg.prepare<Adam>(ctx, a, {0x1.8p127, .5, .5, 0x1p-126, 0.}).call(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  s.t.host[0] = 1;
  for (size_t i = 0; i < n; ++i) {
    s.w.host[i] = -0x1.8p126f;
    s.m.host[i] = 0x1.8p-127f;
    s.p.host[i] = 0xfec0;
  }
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
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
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
void ordinary(const sdk::Registry &reg, Context ctx) {
  constexpr size_t n = 131072;
  State s({n, n, n, n});
  const Adam::Attrs attrs{.001, .9, .999, 1e-8, .01};
  const auto a = s.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, attrs);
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
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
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

void bias(const sdk::Registry &reg, Context ctx) {
  State s({2, 1});
  s.g.host[0] = bf16(1); s.g.host[1] = bf16(-1); s.g.host[2] = 0;
  s.w.host[0] = 1; s.w.host[1] = -2; s.w.host[2] = 8;
  s.t.host[0] = 0; s.t.host[1] = 3;
  for (int i = 0; i < 3; ++i) s.m.host[i] = s.v.host[i] = 0;
  s.upload();
  const auto a = s.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, {.5, .5, .75, 1., 0.});
  for (int step = 1; step <= 2; ++step) {
    plan.call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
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

// The algebraically expanded beta*m + (1-beta)*g is not bitwise lerp.
// Exact sqrt and divisor isolate the staged FP32 moment and addcdiv.
void staged(const sdk::Registry &reg, Context ctx) {
  State s({3, 1, 65537});
  for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = 0;
  for (size_t i = 0; i < s.n; ++i) {
    s.w.host[i] = float(int(i % 89) - 44) / 37.f;
    s.m.host[i] = float(int(i % 97) - 48) / 41.f;
    s.v.host[i] = 0;
    s.g.host[i] = bf16(i % 2 ? -1.f : 1.f);
  }
  s.upload();
  const auto a = s.bind(ctx, 0);
  const Adam::Attrs attrs{.1, .9, .75, 1., .01};
  auto plan = reg.prepare<Adam>(ctx, a, attrs);
  require(plan.workspace_size_in_bytes() == 48, "per-shard table size");
  plan.call(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = 1;
  for (size_t i = 0; i < s.n; ++i) {
    const float g = i % 2 ? -1.f : 1.f;
    s.m.host[i] = std::fma(.1f, g - s.m.host[i], s.m.host[i]);
    s.v.host[i] = .25f;
    s.w.host[i] = std::fma(-1.f, s.m.host[i] / 2.f, .999f * s.w.host[i]);
    s.p.host[i] = bf16(s.w.host[i]);
  }
  s.verify();
  std::cout << "PASS exact FP32 lerp and staged writeback, mixed tail\n";
}

// A common residue permits aligned interior tiles. One divergent pointer
// must keep its own shard on the scalar path without changing neighbours.
void residues(const sdk::Registry &reg, Context ctx) {
  const std::vector<size_t> lengths{32767, 32768, 32769, 65533, 65534, 65535, 65536, 65537};
  State original(lengths);
  original.upload();
  const Adam::Attrs attrs{.125, 0., 0., 1., 0.};
  auto plan = reg.prepare<Adam>(ctx, original.bind(ctx, 0), attrs);
  Stream alternate;
  ctx.stream = alternate.value;
  for (unsigned off : {1, 3, 2, 0}) {
    State live(lengths);
    auto a = live.bind(ctx, off);
    // Shift the complete gradient buffer by one element on the last run.
    const size_t skew = off == 0 ? 1 : 0;
    size_t start = off;
    for (size_t j = 0; j < lengths.size(); ++j) {
      live.t.host[j] = j * 100000;
      a.grad[j].data() = live.g.at(start + skew);
      start += lengths[j];
    }
    for (size_t i = off; i < off + live.n; ++i) {
      live.g.host[i + skew] = i % 3 == 0 ? 0x8000 : bf16(i % 3 == 1 ? 1.f : -1.f);
      live.m.host[i] = -1.f;
      live.v.host[i] = 0;
      live.w.host[i] = i % 2 ? 0x1.01p0f : -0x1.03p0f;
    }
    live.upload();
    plan.call(ctx, a);
    check(mcStreamSynchronize(alternate.value));
    for (size_t j = 0; j < lengths.size(); ++j) ++live.t.host[j];
    for (size_t i = off; i < off + live.n; ++i) {
      const float g = i % 3 == 0 ? -0.f : (i % 3 == 1 ? 1.f : -1.f);
      live.m.host[i] = g;
      live.v.host[i] = g * g;
      live.w.host[i] -= .0625f * g;
      live.p.host[i] = bf16(live.w.host[i]);
    }
    live.verify();
    original.verify();
  }
  std::cout << "PASS residues, mixed tails, skew, signed zero and independent steps\n";
}

// Inverting a rounded lerp weight changes a small beta even when all
// inputs, intermediates and results are finite. Use independent counters
// and an exact power-of-two input to expose coefficient loss directly.
void small_betas(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  for (double beta : {0x1p-27, 0x1.8p-25, 0x1.8p-24, 0x1.8p-20, .0001, .02}) {
    State s({4, 1});
    s.t.host[0] = 0;
    s.t.host[1] = 8;
    for (size_t i = 0; i < s.n; ++i) {
      s.g.host[i] = 0;
      s.w.host[i] = s.v.host[i] = 0;
      s.m.host[i] = i % 2 ? -0x1p26f : 0x1p26f;
    }
    s.upload();
    const auto a = s.bind(ctx, 0);
    reg.prepare<Adam>(ctx, a, {1., beta, .999, 1., 0.}, policy).call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    ++s.t.host[0]; ++s.t.host[1];
    for (size_t i = 0; i < s.n; ++i) {
      const auto t = i < s.sizes.front() ? s.t.host[0] : s.t.host[1];
      const double first = beta * s.m.host[i];
      const double correction = 1. - std::pow(beta, t);
      s.m.host[i] = float(first);
      s.w.host[i] = float(-first / correction);
      s.p.host[i] = bf16(s.w.host[i]);
    }
    s.verify();
  }
  // The old second moment must also use beta2 directly.
  State s({1});
  s.t.host[0] = 0;
  s.g.host[0] = 0;
  s.m.host[0] = s.w.host[0] = 0;
  s.v.host[0] = 0x1p26f;
  s.upload();
  const auto a = s.bind(ctx, 0);
  const auto near_one = std::nextafter(1., 0.);
  require(!reg.can_prepare<Adam>(ctx, a, {1., near_one, .999, 1., 0.}, policy) &&
          !reg.can_prepare<Adam>(ctx, a, {1., .9, near_one, 1., 0.}, policy), "rounded beta");
  reg.prepare<Adam>(ctx, a, {1., .9, 0x1.8p-25, 1., 0.}, policy).call(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  s.t.host[0] = 1;
  s.v.host[0] = 3;
  s.p.host[0] = 0;
  s.verify();
  std::cout << "PASS small betas, beta1=3*2^-26 yields m=3, master=-0x1.800002p1, param=-3\n";
}

// g*g exceeds FP32, but (1-beta2)*g*g = 2^122. Check the corrected
// divisor and writeback as well as the stored moment on both schedules.
void scaled_square(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  Array<Bits> table(512);
  ctx.workspace = table.at(0);
  ctx.workspace_size_in_bytes = table.bytes();
  for (size_t n : {10240, 32769}) {
    State s(std::vector<size_t>(37, n));
    for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = 0;
    for (size_t i = 0; i < s.n; ++i) {
      s.g.host[i] = bf16(i % 2 ? 0x1p65f : -0x1p65f);
      s.w.host[i] = 1;
      s.m.host[i] = s.v.host[i] = 0;
    }
    s.upload();
    const auto a = s.bind(ctx, 0);
    const Adam::Attrs attrs{.25, .5, 1. - 0x1p-8, 1., 0.};
    reg.prepare<Adam>(ctx, a, attrs, policy).call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    for (size_t j = 0; j < s.sizes.size(); ++j) s.t.host[j] = 1;
    for (size_t i = 0; i < s.n; ++i) {
      s.m.host[i] = i % 2 ? 0x1p64f : -0x1p64f;
      s.v.host[i] = 0x1p122f;
      s.w.host[i] = i % 2 ? .75f : 1.25f;
      s.p.host[i] = bf16(s.w.host[i]);
    }
    s.verify();
  }
  std::cout << "PASS finite scaled square for BF16 +/-2^65 and BF16 writeback\n";
}

// Cross the single-block cutoff, both descriptor capacities and a final
// short group. A cached plan must not remember any old addresses.
void grouped_batches(const sdk::Registry &reg, Context ctx) {
  const Policy policy{std::string("metax.maca.multi_tensor_adamw_cast.grouped:") + Adam::hash};
  small_betas(reg, ctx, policy);
  scaled_square(reg, ctx, policy);
  specials(reg, ctx, policy);
  const Adam::Attrs attrs{.25, 0., 0., 1., 0.};
  Array<Bits> table(512);
  Stream other;
  for (unsigned count : {16, 31, 32, 33, 63, 64, 65, 76, 77, 128}) {
    std::vector<size_t> sizes(count, 2560);
    sizes[0] = count == 65 || count == 128 ? 16385 : 16384;
    sizes[1] = 16383;
    State old(sizes);
    old.upload();
    auto plan = reg.prepare<Adam>(ctx, old.bind(ctx, 0), attrs, policy);
    require(plan.provider_id() == policy.provider_id, "unexpected grouped provider");
    const size_t bytes = count <= 32 ? count * 16 : sizes[0] == 16385 ? 1024 : 0;
    require(plan.workspace_size_in_bytes() == bytes, "grouped batch workspace");
    for (size_t offset : {0, 1}) {
      auto run = ctx;
      if (offset) run.stream = other.value;
      run.workspace = bytes ? table.at(0) : nullptr;
      run.workspace_size_in_bytes = bytes;
      State s(sizes);
      for (unsigned j = 0; j < count; ++j)
        s.t.host[j] = j * 1234567;
      for (size_t i = offset; i < offset + s.n; ++i) {
        s.g.host[i] = bf16(i % 2 ? 1.f : -1.f);
        s.w.host[i] = 0x1.01p0f;
        s.m.host[i] = s.v.host[i] = 0;
      }
      s.upload();
      auto a = s.bind(run, offset);
      require(!plan.run_if_supported(run, s.bind(run, offset, 1), attrs), "grouped step alias");
      if (bytes) {
        auto bad = run;
        --bad.workspace_size_in_bytes;
        require(!plan.run_if_supported(bad, a, attrs), "grouped short workspace");
      }
      plan.call(run, a);
      check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
      for (unsigned j = 0; j < count; ++j) ++s.t.host[j];
      for (size_t i = offset; i < offset + s.n; ++i) {
        s.m.host[i] = i % 2 ? 1.f : -1.f;
        s.v.host[i] = 1.f;
        s.w.host[i] -= .125f * s.m.host[i];
        s.p.host[i] = bf16(s.w.host[i]);
      }
      s.verify();
      old.verify();
    }
  }
  std::cout << "PASS grouped batches, tails, workspace and rebound streams\n";
}

void invalid(const sdk::Registry &reg, Context ctx) {
  State state({16, 16});
  state.upload();
  const Adam::Attrs attrs{1e-6, .9, .999, 1e-8, .01};
  const auto a = state.bind(ctx, 0);
  auto plan = reg.prepare<Adam>(ctx, a, attrs);
  auto reject = [&](auto corrupt) {
    auto bad = a;
    corrupt(bad);
    require(!plan.run_if_supported(ctx, bad, attrs), "invalid binding accepted");
  };
  reject([](auto &bad) { bad.grad.clear(); });
  reject([](auto &bad) { bad.param.pop_back(); });
  reject([](auto &bad) { bad.m[1].data() = nullptr; });
  reject([](auto &bad) { bad.step[0].data() = nullptr; });
  reject([&](auto &bad) { bad.m[1].data() = reinterpret_cast<char *>(state.m.at(16)) + 1; });
  reject([&](auto &bad) {
    bad.v.pop_back();
    bad.v.push_back(Tensor(state.v.at(16), {16}, DataType::kFloat32, ctx.device, {2}));
  });
  reject([&](auto &bad) {
    bad.step.pop_back();
    bad.step.push_back(Tensor(state.t.at(1), {1}, DataType::kInt64, ctx.device));
  });
  State empty({0});
  require(!reg.can_prepare<Adam>(ctx, empty.bind(ctx, 0), attrs), "accepted empty shard");
  require(!reg.can_prepare<Adam>(ctx, {}, attrs), "accepted empty lists");
  auto invalid_attrs = attrs;
  invalid_attrs.lr = std::numeric_limits<double>::quiet_NaN();
  require(!reg.can_prepare<Adam>(ctx, a, invalid_attrs), "accepted NaN learning rate");
  mcCtx_t active{}, alternate{};
  check(mcCtxGetCurrent(&active));
  check(mcCtxCreate(&alternate, 0, 0));
  {
    Stream foreign;
    auto other = ctx;
    other.stream = foreign.value;
    State bound({16, 16});
    require(!plan.run_if_supported(other, bound.bind(other, 0), attrs), "changed context");
    check(mcCtxSetCurrent(active));
    require(!reg.can_prepare<Adam>(other, a, attrs) &&
            !plan.run_if_supported(other, a, attrs), "foreign stream");
    check(mcCtxSetCurrent(alternate));
  }
  check(mcCtxDestroy(alternate));
  check(mcCtxSetCurrent(active));
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  state.verify();
  std::cout << "PASS rejected invalid storage, metadata, empty, attributes, context and stream\n";
}
} // namespace

int main(int argc, char **argv) {
  using namespace adam_test;
  Context ctx(isolate(argc, argv));
  Stream stream;
  ctx.stream = stream.value;
  Array<Bits> workspace(256);
  ctx.workspace = workspace.at(0);
  ctx.workspace_size_in_bytes = 512;
  const auto &reg = sdk::global_registry();
  invalid(reg, ctx);
  for (size_t tail : {4096, 4097, 32769, 65535, 65536, 65537}) bindings(reg, ctx, tail);
  bias(reg, ctx);
  staged(reg, ctx);
  residues(reg, ctx);
  grouped_batches(reg, ctx);
  specials(reg, ctx, {});
  small_betas(reg, ctx, {});
  scaled_square(reg, ctx, {});
  ordinary(reg, ctx);
  for (size_t n : {1, 257, 1025, 4096, 4097, 32769, 65536}) cancellation(reg, ctx, n);
  std::cout << "PASS bias, NaN, infinity, ties and finite cancellations\n";
}
