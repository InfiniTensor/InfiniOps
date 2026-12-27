#include "device.h"
#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::GatedDeltaRule;
using BF = infini::rt::BFloat16;

void verify(Context ctx, Queue &other, std::size_t length, std::size_t heads) {
  constexpr std::size_t batch = 2, keys = 64, values = 128;
  const auto rows = batch * length * heads;
  const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  Buffer q((rows * keys + 4) * sizeof(BF)), k(q.bytes);
  Buffer v((rows * values + 4) * sizeof(BF)), out(v.bytes);
  Buffer g((rows + 4) * sizeof(float)), beta(g.bytes);
  auto bind = [&](std::size_t offset) -> Op::Args {
    const Tensor::Shape ks{batch, length, heads, keys}, vs{batch, length, heads, values};
    const Tensor::Shape gs{batch, length, heads};
    return {Tensor(static_cast<BF *>(q.data) + offset, ks, bf, ctx.device),
            Tensor(static_cast<BF *>(k.data) + offset, ks, bf, ctx.device),
            Tensor(static_cast<BF *>(v.data) + offset, vs, bf, ctx.device),
            Tensor(static_cast<float *>(g.data) + offset, gs, fp, ctx.device),
            Tensor(static_cast<float *>(beta.data) + offset, gs, fp, ctx.device),
            Tensor(static_cast<BF *>(out.data) + offset, vs, bf, ctx.device)};
  };
  auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Op>(ctx, bind(1), {}, Policy{"cambricon.bang.gated_delta_rule.pairwise_k128"}),
          "K128 variant accepted K64");
  require(!registry.can_prepare<Op>(ctx, bind(1), {}, Policy{"cambricon.bang.gated_delta_rule.staged_adjoint_k128"}),
          "staged adjoint accepted K64");
  auto plan = registry.prepare<Op>(ctx, bind(1), {});
  require(plan.provider_id() == std::string("cambricon.bang.gated_delta_rule:") + Op::hash,
          "unexpected gated delta provider");
  require(!plan.workspace_size_in_bytes(), "unexpected forward workspace");
  for (std::size_t offset : {1, 2}) {
    if (offset == 2) ctx.stream = other.value;
    const auto a = bind(offset);
    std::vector<BF> query(rows * keys + 4, BF::FromFloat(0)), key(query);
    std::vector<BF> value(rows * values + 4, BF::FromFloat(-37)), expected(value);
    std::vector<float> gate(rows + 4, 0), weight(rows + 4, .5f);
    out.put(expected);
    // A single active key makes the pre-update residual and post-update
    // projection exact. Carry state across token 16, then reset with -inf.
    for (std::size_t b = 0; b < batch; ++b) {
      for (std::size_t h = 0; h < heads; ++h) {
        const auto d = h % 2 ? keys - 1 : 0;
        std::vector<float> state(values, 0);
        for (std::size_t t = 0; t < length; ++t) {
          const auto row = (b * length + t) * heads + h;
          const auto sign = t % 2 ? -1.f : 1.f;
          query[offset + row * keys + d] = BF::FromFloat(sign);
          key[offset + row * keys + d] = BF::FromFloat(1);
          if (t == 17) gate[offset + row] = -std::numeric_limits<float>::infinity();
          if (t % 16 == 15) weight[offset + row] = 1;
          if (t % 16 == 0 && t) weight[offset + row] = 0;
          for (std::size_t j = 0; j < values; ++j) {
            const auto i = offset + row * values + j;
            const float x = float((b + 3*h + j + t + offset) % 7) - 3;
            value[i] = BF::FromFloat(x);
            const float prev = t == 17 ? 0.f : state[j];
            state[j] = prev + weight[offset + row] * (x - prev);
            // The inactive keys add positive zeros to the projection.
            expected[i] = BF::FromFloat(state[j] == 0 ? 0.f : sign * state[j] / 8);
          }
        }
      }
    }
    q.put(query);
    k.put(key);
    v.put(value);
    g.put(gate);
    beta.put(weight);
    const auto adjacent = bind(offset + 1);
    const Op::Args overlap{a.q, a.k, a.v, a.g, a.beta, adjacent.v};
    require(!registry.can_prepare<Op>(ctx, overlap, {}), "accepted overlapping output");
    require(!plan.run_if_supported(ctx, overlap, {}), "accepted overlapping rebind");
    plan.call(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto actual = out.get<BF>();
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (std::memcmp(&actual[i], &expected[i], sizeof(BF))) {
        std::cerr << "T=" << length << " offset=" << offset << " index=" << i
                  << " expected=" << expected[i].ToFloat() << " actual=" << actual[i].ToFloat() << '\n';
        throw std::runtime_error("projection or guard mismatch");
      }
    }
    require(!std::memcmp(q.get<BF>().data(), query.data(), q.bytes) &&
                !std::memcmp(k.get<BF>().data(), key.data(), k.bytes) &&
                !std::memcmp(v.get<BF>().data(), value.data(), v.bytes) &&
                g.get<float>() == gate && beta.get<float>() == weight,
            "modified input");
  }
}

// 64 entries of 1/8 give a unit key. With beta=1 the first token
// writes K V^T and subsequent residuals vanish. Only the last output
// receives a gradient. Its state adjoint along K cancels in one step.
void verify_projection(Context ctx, std::size_t length, const std::string &suffix) {
  using Backward = contracts::GatedDeltaRuleBackward;
  constexpr std::size_t keys = 128;
  const std::size_t values = length == 134 ? 128 : 32;
  const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  Buffer q(length * keys * sizeof(BF)), k(q.bytes), v(length * values * sizeof(BF));
  Buffer g(length * sizeof(float)), beta(g.bytes), out(v.bytes), grad(v.bytes);
  Buffer dq(q.bytes), dk(k.bytes), dv(v.bytes), dg(g.bytes), db(g.bytes);
  std::vector<BF> x(length * keys, BF::FromFloat(0)), y(length * values, BF::FromFloat(1));
  std::vector<BF> dy(y.size(), BF::FromFloat(0));
  std::vector<float> zeros(length, 0), ones(length, 1);
  // A single active lane gives exact cancellation with direct sumpool too.
  const bool direct = suffix.empty();
  if (direct) {
    for (std::size_t i = keys - 1; i < x.size(); i += keys) x[i] = BF::FromFloat(1);
  } else {
    for (std::size_t i = 1; i < x.size(); i += 2) x[i] = BF::FromFloat(.125f);
  }
  dy[(length - 1) * values] = BF::FromFloat(1);
  q.put(x); k.put(x); v.put(y); grad.put(dy); g.put(zeros); beta.put(ones);
  const auto data = [&](Buffer &b, std::size_t dim) {
    return Tensor(b.data, {1, length, 1, dim}, bf, ctx.device);
  };
  const auto gate = [&](Buffer &b) { return Tensor(b.data, {1, length, 1}, fp, ctx.device); };
  const Op::Args f{data(q, keys), data(k, keys), data(v, values), gate(g), gate(beta), data(out, values)};
  const Backward::Args b{f.q, f.k, f.v, f.g, f.beta, data(grad, values), data(dq, keys),
                         data(dk, keys), data(dv, values), gate(dg), gate(db)};
  const Policy fw{direct ? "" : "cambricon.bang.gated_delta_rule." + suffix};
  const Policy bw{direct ? "" : "cambricon.bang.gated_delta_rule_backward." + suffix};
  auto &registry = sdk::global_registry();
  auto forward = registry.prepare<Op>(ctx, f, {}, fw);
  auto backward = registry.prepare<Backward>(ctx, b, {}, bw);
  if (!direct)
    require(forward.provider_id() == fw.provider_id && backward.provider_id() == bw.provider_id,
            "expected explicit K128 projections");
  require(!forward.capture_safe() && !backward.capture_safe(), "unexpected graph support");
  require(registry.prepare<Op>(ctx, f, {}).provider_id() ==
              std::string("cambricon.bang.gated_delta_rule:") + Op::hash &&
          registry.prepare<Backward>(ctx, b, {}).provider_id() ==
              std::string("cambricon.bang.gated_delta_rule_backward:") + Backward::hash,
          "K128 changed a K128 default");
  auto no_queue = ctx;
  no_queue.stream = nullptr;
  require(!registry.can_prepare<Op>(no_queue, f, {}, fw) &&
          !registry.can_prepare<Backward>(no_queue, b, {}, bw) &&
          !forward.run_if_supported(no_queue, f, {}) && !backward.run_if_supported(no_queue, b, {}), "accepted missing queue");
  Buffer workspace(backward.workspace_size_in_bytes());
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes - 1;
  require(!backward.run_if_supported(ctx, b, {}), "accepted short workspace");
  ctx.workspace_size_in_bytes = workspace.bytes;
  forward.validate_execution(ctx, f);
  backward.validate_execution(ctx, b);
  forward.call(ctx, f);
  backward.call(ctx, b);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  const float scale = 1.f / std::sqrt(float(keys));
  const auto rounded = [](float z) { return BF::FromFloat(z).ToFloat(); };
  for (auto z : out.get<BF>()) require(z.ToFloat() == rounded(scale), "K128 output");
  const auto a = dq.get<BF>(), c = dk.get<BF>(), d = dv.get<BF>();
  for (std::size_t i = 0; i < x.size(); ++i) {
    const float expected = i / keys + 1 == length ? rounded(x[i].ToFloat() * scale) : 0.f;
    require(a[i].ToFloat() == expected, "K128 dq");
    require(c[i].ToFloat() == (length == 1 ? expected : -expected), "K128 dk");
  }
  for (std::size_t i = 0; i < d.size(); ++i)
    require(d[i].ToFloat() == rounded(dy[i].ToFloat() * scale), "K128 dv");
  require(dg.get<float>() == zeros, "K128 dg");
  if (length == 1) zeros[0] = scale;
  require(db.get<float>() == zeros, "K128 dbeta");

  // The singleton tail starts with projection 1. Its residual is 3-1=2,
  // while its update is only 1. dbeta needs the unscaled residual.
  if (length == 157) {
    const auto last = (length - 1) * values;
    y[last] = BF::FromFloat(3);
    ones.back() = 0.5f;
    v.put(y);
    beta.put(ones);
    forward.call(ctx, f);
    backward.call(ctx, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(out.get<BF>()[last].ToFloat() == rounded(2 * scale), "tail update");
    require(db.get<float>().back() == 2 * scale, "tail unscaled residual");
    const auto vgrad = dv.get<BF>();
    require(vgrad[last].ToFloat() == rounded(0.5f * scale) &&
            vgrad[last - values].ToFloat() == rounded(0.5f * scale), "tail checkpoint adjoint");
  }

  // W=12. Reset just before the last checkpoint, then carry the state
  // over it. Only the final lane of the fourth value tile seeds the adjoint.
  if (length == 134) {
    constexpr std::size_t reset = 131;
    std::vector<float> gates(length, 0), update(length, 1);
    gates[reset] = -std::numeric_limits<float>::infinity();
    gates[reset + 1] = -0.125f;
    update[reset + 1] = update[reset + 2] = 0;
    dy[(length - 1) * values] = BF::FromFloat(0);
    dy.back() = BF::FromFloat(1);
    grad.put(dy);
    g.put(gates);
    beta.put(update);
    forward.call(ctx, f);
    backward.call(ctx, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const float carried = scale * std::exp(-0.125f);
    const auto result = out.get<BF>(), qgrad = dq.get<BF>(), kgrad = dk.get<BF>(), vgrad = dv.get<BF>();
    const auto ggrad = dg.get<float>(), bgrad = db.get<float>();
    for (std::size_t t = 0; t < length; ++t) {
      const float gate_grad = t > reset ? carried : 0.f;
      const float beta_grad = t < reset ? 0.f : (t == reset ? carried : scale - carried);
      require(std::abs(ggrad[t] - gate_grad) < 2e-6f && std::abs(bgrad[t] - beta_grad) < 2e-6f,
              "K128 gate adjoint across checkpoint");
      for (std::size_t j = 0; j < values; ++j) {
        const auto i = t * values + j;
        require(result[i].ToFloat() == rounded(t > reset ? carried : scale), "checkpoint output");
        require(vgrad[i].ToFloat() == (t == reset && j + 1 == values ? rounded(carried) : 0.f),
                "checkpoint dv");
      }
      for (std::size_t j = 0; j < keys; ++j) {
        const auto i = t * keys + j;
        const float expected = rounded(carried * x[i].ToFloat());
        require(qgrad[i].ToFloat() == (t + 1 == length ? expected : 0.f), "checkpoint dq");
        require(kgrad[i].ToFloat() == (t == reset ? expected : 0.f), "checkpoint dk");
      }
    }
  }

  // Write the state once, then test decay on both sides of the small-gate
  // boundary and a hard reset. The independent reference is exp(sum(g)).
  if (length == 65) {
    std::vector<float> gates(length, -0.0005f), update(length, 0);
    gates[0] = 0;
    gates[1] = -0.125f;
    gates[2] = std::nextafter(-0.125f, -1.f);
    gates[3] = std::nextafter(-0.125f, 0.f);
    gates[60] = -std::numeric_limits<float>::infinity();
    update[0] = 1;
    g.put(gates);
    beta.put(update);
    forward.call(ctx, f);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto decayed = out.get<BF>();
    double log_weight = 0;
    for (std::size_t t = 0; t < length; ++t) {
      log_weight += gates[t];
      const float expected = rounded(float(std::exp(log_weight) / std::sqrt(double(keys))));
      for (std::size_t j = 0; j < values; ++j)
        require(decayed[t * values + j].ToFloat() == expected, "K128 decay or reset");
    }
  }
}
// One nonzero key and a single nonzero output gradient. Reciprocal
// powers of two keep the query and gate derivatives at unit scale
// even when the value or upstream gradient is tiny.
void verify_range(Context ctx, const std::string &suffix) {
  using Backward = contracts::GatedDeltaRuleBackward;
  constexpr std::size_t keys = 128, values = 96;
  Buffer q(keys * sizeof(BF)), k(q.bytes), v(values * sizeof(BF)), grad(v.bytes);
  Buffer g(sizeof(float)), beta(g.bytes), out(v.bytes);
  Buffer dq(q.bytes), dk(k.bytes), dv(v.bytes), dg(g.bytes), db(g.bytes);
  auto data = [&](Buffer &a) {
    return Tensor(a.data, {1, 1, 1, a.bytes / sizeof(BF)}, DataType::kBFloat16, ctx.device);
  };
  auto gate = [&](Buffer &a) { return Tensor(a.data, {1, 1, 1}, DataType::kFloat32, ctx.device); };
  const Op::Args f{data(q), data(k), data(v), gate(g), gate(beta), data(out)};
  const Backward::Args b{f.q, f.k, f.v, f.g, f.beta, data(grad), data(dq), data(dk), data(dv), gate(dg), gate(db)};
  auto &reg = sdk::global_registry();
  const Policy fw{"cambricon.bang.gated_delta_rule." + suffix};
  const Policy bw{"cambricon.bang.gated_delta_rule_backward." + suffix};
  auto forward = reg.prepare<Op>(ctx, f, {}, fw);
  auto backward = reg.prepare<Backward>(ctx, b, {}, bw);
  require(forward.provider_id() == fw.provider_id && backward.provider_id() == bw.provider_id, "range provider");
  Buffer memory(backward.workspace_size_in_bytes());
  ctx.workspace = memory.data;
  ctx.workspace_size_in_bytes = memory.bytes;
  std::vector<BF> key(keys, BF::FromFloat(0)), value(values, BF::FromFloat(0)), dy(value);
  key.back() = BF::FromFloat(1);
  q.put(key);
  k.put(key);
  std::vector<float> weight{1}, decay{-std::numeric_limits<float>::infinity()};
  beta.put(weight);
  g.put(decay);
  const float scale = 1.f / std::sqrt(float(keys));
  const auto rounded = [](float a) { return BF::FromFloat(a).ToFloat(); };
  for (int exponent : {-110, -24, 0, 24, 110}) {
    const float x = -std::ldexp(1.f, exponent), y = std::ldexp(1.f, -exponent);
    value.back() = BF::FromFloat(x);
    dy.back() = BF::FromFloat(y);
    v.put(value);
    grad.put(dy);
    forward.validate_execution(ctx, f);
    backward.validate_execution(ctx, b);
    forward.run(ctx, f);
    backward.run(ctx, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto o = out.get<BF>(), d = dv.get<BF>(), a = dq.get<BF>(), c = dk.get<BF>();
    for (std::size_t j = 0; j < values; ++j) {
      require(o[j].ToFloat() == (j + 1 == values ? rounded(x * scale) : 0.f), "range output");
      require(d[j].ToFloat() == (j + 1 == values ? rounded(y * scale) : 0.f), "range dv");
    }
    for (std::size_t j = 0; j < keys; ++j) {
      const float expected = j + 1 == keys ? rounded(-scale) : 0.f;
      require(a[j].ToFloat() == expected && c[j].ToFloat() == expected, "range dq or dk");
    }
    require(dg.get<float>()[0] == 0 && db.get<float>()[0] == -scale, "range gate gradient");
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, other;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  for (auto heads : {1, 13, 48})
    for (auto n : {1, 2, 15, 16, 17, 18, 31, 32, 33, 65}) verify(ctx, other, n, heads);
  for (auto n : {1, 2, 17, 134, 157, 169, 256, 257, 283})
    verify_projection(ctx, n, {});
  for (const auto *suffix : {"pairwise_k128", "staged_adjoint_k128"}) {
    for (auto n : {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 134})
      verify_projection(ctx, n, suffix);
    // Exercise the staged reverse sweep at complete and partial window
    // boundaries, including a single-token tail (T=157, W=13).
    if (std::string(suffix) == "staged_adjoint_k128")
      for (auto n : {128, 137, 153, 155, 157, 169, 186, 221, 283})
        verify_projection(ctx, n, suffix);
    verify_range(ctx, suffix);
    std::cout << suffix << " strict projections and T1 range passed\n";
  }
  std::cout << "Cambricon gated delta forward and pairwise backward passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
