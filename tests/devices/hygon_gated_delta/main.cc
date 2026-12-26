#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule.h>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;

struct Data {
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  explicit Data(const std::vector<BF> &values) {
    void *p = nullptr;
    checked(cudaMalloc(&p, values.size() * sizeof(BF)));
    ptr.reset(p);
    checked(cudaMemcpy(p, values.data(), values.size() * sizeof(BF), cudaMemcpyHostToDevice));
  }
  void check(const std::vector<BF> &expected) const {
    std::vector<BF> actual(expected.size());
    const auto bytes = expected.size() * sizeof(BF);
    checked(cudaMemcpy(actual.data(), ptr.get(), bytes, cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), expected.data(), bytes), "BF16 result or guard mismatch");
  }
};

// One active key per head makes the recurrence scalar and exactly dyadic.
// Exercise different group mappings and both ends of each key row.
void test(const Context &ctx, std::size_t length, bool chunk, std::size_t dk = 128, std::size_t width = 128) {
  constexpr std::size_t batch = 2;
  const std::size_t heads = chunk ? 6 : 48;
  const std::size_t keys = chunk ? 2 : heads;
  const std::size_t rows = batch * length * heads;
  const auto zero = BF::FromFloat(0.f), guard = BF::FromFloat(-123.f);
  std::vector<BF> q(batch * length * keys * dk, zero), k(q);
  std::vector<BF> v(rows * width), expected(v.size() + 1, guard);
  std::vector<BF> initial(batch * heads * width * dk, zero);
  auto final = initial;
  for (std::size_t b = 0; b < batch; ++b) {
    for (std::size_t h = 0; h < heads; ++h) {
      const auto key = h / (heads / keys);
      const auto d = key % 2 ? dk - 1 : 0;
      for (std::size_t col = 0; col < width; ++col) {
        const auto offset = ((b * heads + h) * width + col) * dk + d;
        float s = chunk ? 2.f : 0.f;
        initial[offset] = BF::FromFloat(s);
        for (std::size_t t = 0; t < length; ++t) {
          const auto p = ((b * length + t) * keys + key) * dk + d;
          q[p] = BF::FromFloat(t % 2 ? -1.f : 1.f);
          k[p] = BF::FromFloat(1.f);
          const auto ix = ((b * length + t) * heads + h) * width + col;
          const float value = float(1 + (b + h + col + t) % 4);
          v[ix] = BF::FromFloat(value);
          s += .5f * (value - s);
          expected[ix] = BF::FromFloat(q[p].ToFloat() * s / std::sqrt(float(dk)));
        }
        final[offset] = BF::FromFloat(s);
      }
    }
  }
  Data query(q), key(k), value(v), state(initial);
  Data result(std::vector<BF>(expected.size(), guard)), dest(std::vector<BF>(final.size(), guard));
  Buffer gate(std::vector<float>(rows, 0.f)), beta(std::vector<float>(rows, .5f));
  const auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
  Tensor Q(query.ptr.get(), {batch,length,keys,dk}, bf, ctx.device);
  Tensor K(key.ptr.get(), Q.shape(), bf, ctx.device);
  Tensor V(value.ptr.get(), {batch,length,heads,width}, bf, ctx.device);
  Tensor G(gate.data.get(), {batch,length,heads}, fp, ctx.device);
  Tensor B(beta.data.get(), G.shape(), fp, ctx.device);
  Tensor O(result.ptr.get(), V.shape(), bf, ctx.device);
  if (chunk) {
    Tensor S(state.ptr.get(), {batch,heads,width,dk}, bf, ctx.device);
    Tensor Z(dest.ptr.get(), S.shape(), bf, ctx.device);
    using Op = contracts::ChunkGatedDeltaRule;
    Op::Args args{Q,K,V,G,B,S,{},{},{},O,Z};
    auto plan = sdk::global_registry().prepare<Op>(ctx, args, {false,64});
    require(plan.provider_id() == "hygon_dtk.hygon.sequence.chunk_gated_delta_rule.native", "chunk provider");
    plan.run(ctx, args);
  } else {
    using Op = contracts::GatedDeltaRule;
    Op::Args args{Q,K,V,G,B,O};
    auto plan = sdk::global_registry().prepare<Op>(ctx, args, {});
    require(plan.provider_id() == "hygon.dtk.gated_delta_rule", "forward provider");
    plan.run(ctx, args);
  }
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  result.check(expected);
  if (chunk) {
    state.check(initial);
    dest.check(final);
  }
}
} // namespace

int main() {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose a single Hygon device");
  checked(cudaSetDevice(0));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  for (auto t : {1, 3, 64, 65, 186})
    for (bool chunk : {false, true}) test(ctx, t, chunk);
  test(ctx, 65, true, 64, 127);
  test(ctx, 3, true, 128, 1);
  std::cout << "Hygon gated delta forward passed\n";
}
