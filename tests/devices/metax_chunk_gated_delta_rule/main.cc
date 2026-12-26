#include <infini/ops/contracts/chunk_gated_delta_rule.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Chunk = contracts::ChunkGatedDeltaRule;
using Bits = std::uint16_t;

Bits bf16(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Bits((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template<class T> struct Array {
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Array(const std::vector<T> &x) {
    void *p = nullptr;
    check(mcMalloc(&p, x.size() * sizeof(T)));
    ptr.reset(p);
    check(mcMemcpy(p, x.data(), x.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void verify(const std::vector<T> &x) const {
    std::vector<T> actual(x.size());
    check(mcMemcpy(actual.data(), ptr.get(), x.size() * sizeof(T), mcMemcpyDeviceToHost));
    require(actual == x, "chunk state or output mismatch");
  }
};

// Empty request, one full chunk and a short tail, then a singleton.
// One-hot K and Q make the FP32 update an exact average in these cases.
void verify(const sdk::Registry &registry, const Context &prepare, const Context &run,
            std::size_t dk) {
  constexpr std::size_t tokens = 66, heads = 2, dv = 128;
  const std::vector<std::int32_t> bounds{0, 0, 65, 66};
  const auto row = heads * dv;
  const auto guard = bf16(-17.f);
  std::vector<Bits> keys(2 + tokens * dk), values(2 + tokens * row, guard);
  std::vector<Bits> initial(2 + 3 * row * dk, bf16(2.f));
  initial.front() = initial.back() = guard;
  auto expected = initial;
  auto output = values;
  for (std::size_t t = 0; t < tokens; ++t) {
    const auto col = (t * 37) % 64 + dk - 64;
    keys[1 + t * dk + col] = bf16(1.f);
    for (std::size_t j = 0; j < row; ++j) {
      const float v = 2.f * (1 + j % 7);
      values[1 + t * row + j] = bf16(v);
      float next = (2.f + v) * .5f;
      if (t == 64) next = (next + v) * .5f;
      expected[1 + ((t == 65 ? 2 : 1) * row + j) * dk + col] = bf16(next);
      output[1 + t * row + j] = bf16(next / std::sqrt(float(dk)));
    }
  }
  Array<Bits> q(keys), k(keys), v(values), state(initial);
  Array<std::int32_t> cu(bounds);
  Buffer g(std::vector<float>(heads * tokens, 0.f)), beta(std::vector<float>(heads * tokens, .5f));
  auto tensor = [&](const Array<Bits> &x, Tensor::Shape shape) {
    return Tensor(static_cast<Bits *>(x.ptr.get()) + 1, shape, DataType::kBFloat16, run.device);
  };
  const auto s = tensor(state, {3, heads, dv, dk}), y = tensor(v, {1, tokens, heads, dv});
  Chunk::Args args{tensor(q, {1, tokens, 1, dk}), tensor(k, {1, tokens, 1, dk}), y,
                   Tensor(g.storage.get(), {1, tokens, heads}, DataType::kFloat32, run.device),
                   Tensor(beta.storage.get(), {1, tokens, heads}, DataType::kFloat32, run.device),
                   s, Tensor(cu.ptr.get(), {4}, DataType::kInt32, run.device), {}, {}, y, s};
  auto plan = registry.prepare<Chunk>(prepare, args, {false, 64});
  plan.run(run, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
  q.verify(keys);
  k.verify(keys);
  cu.verify(bounds);
  v.verify(output);
  state.verify(expected);
}
} // namespace

int main() {
  try {
    check(mcSetDevice(0));
    Stream first, second;
    Context a(Device(Device::Type::kMetax, 0)), b(a.device);
    a.stream = first.value;
    b.stream = second.value;
    for (auto dk : {64, 128}) verify(sdk::global_registry(), a, b, dk);
    std::cout << "METAX_CHUNK_DELTA_PASS\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
