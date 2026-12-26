#include "device.h"
#include <infini/ops/contracts/gated_delta_rule.h>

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
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, other;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  for (auto heads : {1, 13, 48})
    for (auto n : {1, 2, 15, 16, 17, 18, 31, 32, 33, 65}) verify(ctx, other, n, heads);
  std::cout << "Cambricon gated delta forward passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
