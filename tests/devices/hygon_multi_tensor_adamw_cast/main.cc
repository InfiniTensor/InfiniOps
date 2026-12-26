#include "state.h"

#include <algorithm>
#include <iostream>

namespace {
using namespace adam_test;

void bindings(const sdk::Registry &reg, Context ctx, const Policy &policy, size_t tail,
              size_t shards = 33, size_t common = 1028) {
  std::vector<size_t> lengths(shards, common);
  lengths.back() = tail;
  State old(lengths);
  old.upload();
  const Adam::Attrs attrs{0.5, 0., 0., 1., 0.25};
  auto plan = reg.prepare<Adam>(ctx, old.bind(ctx, 8), attrs, policy);
  require(plan.provider_id() == std::string("hygon.dtk.multi_tensor_adamw_cast:") + Adam::hash,
          "unexpected provider");
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan");
  Stream second;
  for (size_t off : {8, 1}) {
    State live(lengths);
    if (off == 1) ctx.stream = second.handle;
    for (size_t j = 0; j < lengths.size(); ++j)
      live.t.host[j] = j + 1 == lengths.size() ? std::numeric_limits<std::int64_t>::max() - 1 : j;
    for (size_t i = off; i < off + live.n; ++i) {
      live.g.host[i] = bf16(i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f);
      live.w.host[i] = float(int(i % 97) - 48) * 0.03125f + 0x1.000002p-2f;
      live.m.host[i] = -1;
      live.v.host[i] = 2;
    }
    live.upload();
    auto empty = live.bind(ctx, off);
    empty.param.pop_back();
    require(!plan.run_if_supported(ctx, empty, attrs), "unequal lists");
    require(!reg.can_prepare<Adam>(ctx, {}, attrs, policy), "empty lists");
    auto wrong = ctx;
    wrong.device = Device(Device::Type::kHygon, 1);
    require(!plan.run_if_supported(wrong, live.bind(ctx, off), attrs), "wrong stream device");
    for (int alias : {1, 2, 3, 4})
      require(!plan.run_if_supported(ctx, live.bind(ctx, off, alias), attrs), "accepted alias");
    auto a = live.bind(ctx, off);
    auto missing = ctx;
    missing.stream = nullptr;
    require(!plan.run_if_supported(missing, a, attrs), "missing stream");
    auto null_storage = a;
    null_storage.param.pop_back();
    null_storage.param.push_back(Tensor(nullptr, {tail}, DataType::kBFloat16, ctx.device));
    require(!plan.run_if_supported(ctx, null_storage, attrs), "null storage");
    auto zero_size = a;
    zero_size.grad.pop_back();
    zero_size.grad.push_back(Tensor(live.g.at(off), {0}, DataType::kBFloat16, ctx.device));
    require(!reg.can_prepare<Adam>(ctx, zero_size, attrs, policy), "empty entry");
    auto vector_step = a;
    vector_step.step.pop_back();
    vector_step.step.push_back(Tensor(live.t.at(shards - 1), {1}, DataType::kInt64, ctx.device));
    require(!reg.can_prepare<Adam>(ctx, vector_step, attrs, policy), "nonscalar step");
    auto changed = attrs;
    changed.wd = 0;
    require(!plan.run_if_supported(ctx, a, changed), "stale coefficient");
    changed.beta1 = std::nextafter(1., 0.);
    require(!reg.can_prepare<Adam>(ctx, a, changed, policy), "rounded beta");
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    live.verify();
    plan.call(ctx, a);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    for (size_t j = 0; j < lengths.size(); ++j) ++live.t.host[j];
    for (size_t i = off; i < off + live.n; ++i) {
      const float grad = i % 3 == 0 ? 0.f : i % 3 == 1 ? 1.f : -1.f;
      live.m.host[i] = grad;
      live.v.host[i] = grad * grad;
      // Decay rounds before subtraction. A zero gradient still decays.
      volatile float decayed = .875f * live.w.host[i];
      live.w.host[i] = decayed - .25f * grad;
      live.p.host[i] = bf16(live.w.host[i]);
    }
    live.verify();
    old.verify();
  }
  std::cout << plan.provider_id() << " independent steps, aliases, stream, rebind, tail=" << tail
            << " shards=" << shards << " common=" << common << std::endl;
}

void signed_zero(const sdk::Registry &reg, Context ctx, const Policy &policy) {
  State s({1025});
  std::fill_n(s.g.host.begin(), s.n, Bits(0x8000));
  std::fill_n(s.m.host.begin(), s.n, -1.f);
  s.t.host[0] = 0;
  s.upload();
  const auto a = s.bind(ctx, 0);
  reg.prepare<Adam>(ctx, a, {.001, 0., 0., 1e-8, 0.}, policy).call(ctx, a);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  std::fill_n(s.m.host.begin(), s.n, -0.f);
  s.m.verify("lerp negative zero");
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
  s.t.host[1] = 0;
  s.upload();
  const auto a = s.bind(ctx, 0);
  reg.prepare<Adam>(ctx, a, {.5, .75, 0., 1., 0.}, policy).call(ctx, a);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  s.g.verify("special gradient");
  ++s.t.host[0]; ++s.t.host[1];
  s.t.verify("special step");
  s.w.read(); s.m.read(); s.v.read(); s.p.read();
  for (size_t i = 0; i < s.n; ++i) {
    size_t j = i % 8;
    if (j == 2 || j == 3 || j == 4) {
      require(std::isnan(s.w.host[i]) && s.p.host[i] == 0x7fff, "NaN writeback");
      if (j == 4) require(std::isnan(s.m.host[i]) && std::isnan(s.v.host[i]), "NaN state");
      else require(s.m.host[i] == (j == 2 ? INFINITY : -INFINITY) && s.v.host[i] == INFINITY,
                   "infinite state");
    } else {
      const float g = j == 5 ? 1.f : j == 6 ? -1.f : 0.f;
      const float w = (j == 7 ? 0x1.03p0f : 0x1.01p0f) - .25f * g;
      require(s.m.host[i] == .25f * g && s.v.host[i] == g * g && s.w.host[i] == w &&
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
  auto master = w, first_fp = m, second_fp = v;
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
    checked(cudaDeviceSynchronize());
    plan.call(ctx, a);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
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
        // Also require exact FP32 state against the actual scalar DTK
        // operation boundaries, including explicit fused multiply-adds.
        first_fp[i] = std::fma(.1f, float(g) - first_fp[i], first_fp[i]);
        second_fp[i] = std::fma(.001f, float(g * g), .999f * second_fp[i]);
        const float denom = std::sqrt(second_fp[i]) / float(scale) + 1e-8f;
        master[i] = std::fma(float(-attrs.lr / correction), first_fp[i] / denom,
                             float(1. - attrs.lr * attrs.wd) * master[i]);
        require(first_fp[i] == s.m.host[i] && second_fp[i] == s.v.host[i] &&
                master[i] == s.w.host[i] && s.p.host[i] == bf16(master[i]), "staged recurrence");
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
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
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
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "isolate one Hygon device");
  char bus[64]{};
  checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(argc == 2 && !std::strcmp(bus, argv[1]), "expected PCI address");
  infini::rt::DeviceGuard active(Device::Type::kHygon, 0, true);
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  const auto &reg = sdk::global_registry();
  const Policy policy{};
  for (size_t tail : {1, 511, 512, 513, 1023, 1024, 1025, 4096, 32769, 65536}) bindings(reg, ctx, policy, tail);
  // Fill the last lane of a 64-entry counter grid and exercise both
  // one-block and multi-block batches with a short or long remainder.
  for (size_t shards : {32, 63, 64, 65, 97, 129}) {
    bindings(reg, ctx, policy, 511, shards, 1024);
    bindings(reg, ctx, policy, 1025, shards, 2560);
  }
  bias(reg, ctx, policy);
  signed_zero(reg, ctx, policy);
  specials(reg, ctx, policy);
  ordinary(reg, ctx, policy);
  std::cout << "PASS Hygon native AdamW bias, NaN, infinity, ties, recurrence and rebind\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
