#include "lm_nvidia_fixture.h"
#include <infini/ops/paged_cache_layout.h>

using namespace lm_nvidia_test;
static_assert(!PagedCacheHeadMajorLayout<Device::Type::kNvidia>::value);
static_assert(!PagedCacheHeadMajorLayoutOf(Device::Type::kCpu));

int main() {
  Stream s;
  const std::optional<Tensor> none;
  Buffer<float> x(s, std::vector<float>{1, 2}), w(s, std::vector<float>{0, 0, 0, 1});
  Buffer<float> pool(s, std::vector<float>{0, 0, 0}), out(s, 2), final(s, 3);
  for (bool activate : {false, true}) {
    both<CausalConv1d>(s, [&] { out.poison(); final.poison(); }, [&] {
      compare(out.download(), activate ? std::vector<float>{.7310586f, 1.7615942f}
                                       : std::vector<float>{1, 2}, "activation");
      compare(final.download(), std::vector<float>{0, 1, 2}, "history");
      compare(pool.download(), std::vector<float>(3), "initial state");
    }, x.view({1, 2, 1}), w.view({1, 1, 4}), pool.view({1, 1, 3}),
       none, none, none, none, activate, out.view({1, 2, 1}),
       std::optional<Tensor>{final.view({1, 1, 3})});
  }

  auto act = CausalConv1d::Make(configuration<CausalConv1d>(), x.view({1, 2, 1}),
      w.view({1, 1, 4}), pool.view({1, 1, 3}), none, none, none, none, false,
      out.view({1, 2, 1}), std::optional<Tensor>{final.view({1, 1, 3})});
  Handle handle;
  handle.set_stream(s.value);
  auto apply = [&](bool enabled) {
    (*act)(handle, x.view({1, 2, 1}), w.view({1, 1, 4}), pool.view({1, 1, 3}),
           none, none, none, none, enabled, out.view({1, 2, 1}),
           std::optional<Tensor>{final.view({1, 1, 3})});
  };
  apply(false);
  require(act->capture_safe(), "activated convolution replay support");
  capture_and_replay(s, [&] { apply(true); }, [&] {
    compare(out.download(), std::vector<float>{1, 2}, "before SiLU replay");
  }, [&] {
    compare(out.download(), std::vector<float>{.7310586f, 1.7615942f}, "SiLU replay");
  });
  apply(false);
  compare(out.download(), std::vector<float>{1, 2}, "restored raw convolution");

  using Rule = RecurrentGatedDeltaRule;
  constexpr int d = 128;
  std::vector<float> unit(2 * d), value(2 * d), expected(2 * d);
  unit[0] = unit[d] = value[0] = 1;
  value[d] = 2;
  expected[0] = 1 / std::sqrt(float(d));
  expected[d] = 2 * expected[0];
  Buffer<float> q(s, unit), k(s, unit), v(s, value), y(s, 2 * d), rebound(s, 2 * d);
  Buffer<float> g(s, std::vector<float>(2)), beta(s, std::vector<float>(2, 1));
  std::vector<float> initial(3 * d * d);
  initial[2 * d * d] = 9;
  Buffer<float> state(s, initial);
  Buffer<int> cu(s, std::vector<int>{0, 2, 2}), read(s, std::vector<int>{0, 0}),
              write(s, std::vector<int>{1, 2});
  const auto config = configuration<Rule>();
  auto qt = q.view({1, 2, 1, d}), kt = k.view({1, 2, 1, d}), vt = v.view({1, 2, 1, d});
  auto gt = g.view({1, 2, 1}), bt = beta.view({1, 2, 1}), st = state.view({3, 1, d, d});
  auto bounds = cu.view({3}), from = read.view({2}), to = write.view({2});
  auto reset = [&] { state.upload(initial); y.poison(); };
  std::vector<float> updated(initial.size());
  updated[d * d] = 2;
  both<Rule>(s, reset, [&] {
    compare(y.download(), expected, "packed output");
    compare(state.download(), updated, "state commit including empty interval");
  }, qt, kt, vt, gt, bt, st, bounds, from, to, false, y.view({1, 2, 1, d}));
  auto plan = Rule::Make(config, qt, kt, vt, gt, bt, st, bounds, from, to, false, y.view({1, 2, 1, d}));
  auto replay = [&] {
    (*plan)(handle, qt, kt, vt, gt, bt, st, bounds, from, to, false, rebound.view({1, 2, 1, d}));
  };
  reset();
  require(plan->capture_safe(), "packed replay support");
  capture_and_replay(s, replay, [&] { compare(state.download(), initial, "capture"); }, [&] {
    compare(rebound.download(), expected, "rebound graph");
    compare(state.download(), updated, "replayed state");
  });
  reset();
  write.upload({-1, 3});
  replay();
  compare(rebound.download(), std::vector<float>(2 * d), "invalid slots");
  compare(state.download(), initial, "no invalid write");
  write.upload({1, 2});
  cu.upload({-1, 3, 3});
  rebound.upload(value);
  replay();
  compare(rebound.download(), value, "malformed ranges preserve output");
  compare(state.download(), initial, "malformed ranges preserve state");

  // The reordered single-token spelling must reach the frozen decode route.
  const Tensor::Shape one{1, 1, 1, d};
  std::vector<float> row(d);
  row[0] = 1;
  Buffer<float> query(s, row), key(s, row), val(s, row), decoded(s, d);
  Buffer<float> gate(s, std::vector<float>{0}), factor(s, std::vector<float>{1});
  Buffer<int> src(s, std::vector<int>{0}), dst(s, std::vector<int>{1});
  const std::optional<Tensor> src_slot{src.view({1})}, dst_slot{dst.view({1})};
  const auto strided = q.strided(one, {2 * d, 2 * d, 2 * d, 2});
  require(!Rule::CanMake(config, strided, key.view(one), val.view(one), gate.view({1, 1, 1}),
          factor.view({1, 1, 1}), st, src_slot, dst_slot, false, decoded.view(one), none),
          "reordered decode accepted non-unit innermost stride");
  require(!Rule::CanMake(config, query.view(one), key.view(one), val.view(one), gate.view({1, 1, 1}),
          factor.view({1, 1, 1}), st, src_slot, dst_slot, strided, none, false),
          "original decode accepted non-unit output stride");
  row[0] = expected[0];
  initial[d * d] = 1;
  auto decode_reset = [&] {
    auto clean = initial;
    clean[d * d] = 0;
    state.upload(clean);
    decoded.poison();
  };
  auto verify = [&] {
    compare(decoded.download(), row, "decode output");
    compare(state.download(), initial, "decode state");
  };
  both<Rule>(s, decode_reset, verify, query.view(one), key.view(one), val.view(one),
             gate.view({1, 1, 1}), factor.view({1, 1, 1}), st, src_slot, dst_slot,
             false, decoded.view(one), none);
  both<Rule>(s, decode_reset, verify, query.view(one), key.view(one), val.view(one),
             gate.view({1, 1, 1}), factor.view({1, 1, 1}), st, src_slot, dst_slot,
             decoded.view(one), none, false);
}
