#include "../metax_device_fixture.h"
#include <infini/ops/contracts/embedding_dense_backward.h>
#include <infini/ops/local_providers.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using C = contracts::EmbeddingDenseBackward;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t rows = 35, width = 5120, vocab = 248320;

template<class T> struct Storage {
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Storage(std::size_t n) {
    void *p = nullptr;
    check(mcMalloc(&p, n * sizeof(T)));
    ptr.reset(p);
  }
  T *data() const { return static_cast<T *>(ptr.get()); }
  void put(const std::vector<T> &v) const {
    check(mcMemcpy(data(), v.data(), v.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void verify(const std::vector<T> &v) const {
    std::vector<T> actual(v.size());
    check(mcMemcpy(actual.data(), data(), v.size() * sizeof(T), mcMemcpyDeviceToHost));
    require(actual == v, "input modified");
  }
};

template<class Index>
void exercise(const sdk::Registry &registry, Context ctx, mcStream_t other) {
  constexpr auto dtype = sizeof(Index) == 4 ? DataType::kInt32 : DataType::kInt64;
  const auto device = ctx.device;
  Storage<Word> grad(rows * width + 2), table(vocab * width + 2);
  Storage<Index> ids(rows + 2);
  auto args = [&](std::size_t offset) {
    return C::Args{Tensor(grad.data() + offset, {rows, width}, bf16, device),
                   Tensor(ids.data() + offset, {rows}, dtype, device),
                   Tensor(table.data() + offset, {vocab, width}, bf16, device)};
  };
  auto plan = registry.prepare<C>(ctx, args(0), {1, false});
  require(!plan.workspace_size_in_bytes(), "unexpected dense workspace");
  require(!registry.can_prepare<C>(ctx, args(0), {1, true}), "frequency scaling accepted");

  for (unsigned offset : {0u, 1u, 2u}) {
    if (offset) ctx.stream = offset == 1 ? other : nullptr;
    auto a = args(offset);
    Tensor partial(table.data() + offset + 1, {rows, width}, bf16, device);
    Tensor overlap(table.data() + 16, {rows}, dtype, device);
    Tensor unaligned(reinterpret_cast<char *>(grad.data()) + 1, {rows, width}, bf16, device);
    auto rejected = [&](const Tensor &g, const Tensor &i) {
      return !plan.run_if_supported(ctx, {g, i, a.grad_weight}, {1, false});
    };
    Tensor alias(table.data() + offset, {rows, width}, bf16, device);
    require(rejected(alias, a.indices), "same address accepted");
    require(rejected(partial, a.indices), "partial overlap accepted");
    require(rejected(a.grad_output, overlap), "index overlap accepted");
    require(rejected(unaligned, a.indices), "misalignment accepted");

    std::vector<Index> index(rows + 2, 1);
    const Index key = 7 + offset;
    auto *values = index.data() + offset;
    // Include a partial last mask and duplicates spanning three masks.
    values[0] = values[16] = values[34] = key;
    values[3] = -2;
    values[4] = vocab - 1;
    values[6] = vocab;
    values[7] = std::numeric_limits<Index>::max();
    std::vector<Word> x(rows * width + 2, 0x7fc1);
    auto *g = x.data() + offset;
    // (2^30 + 1) - 2^30 must be +0 in input order. (256 + 1) - 256
    // must be 1, which would be lost if rounded to BF16 at each addition.
    for (std::size_t j = 0; j < width; ++j) {
      g[j] = j % 2 ? 0x4380 : 0x4e80;
      g[16 * width + j] = 0x3f80;
      g[34 * width + j] = g[j] | 0x8000;
      g[4 * width + j] = 0xc000;
    }
    g[4 * width] = 0x7f80;
    g[4 * width + 1] = 0xff80;
    g[4 * width + 2] = 0x8000;
    g[4 * width + 3] = 0x7fc1;
    grad.put(x);
    ids.put(index);
    auto stream = static_cast<mcStream_t>(ctx.stream);
    check(mcMemsetAsync(table.data(), 0x55, (vocab * width + 2) * sizeof(Word), stream));
    plan.run(ctx, a);
    check(mcStreamSynchronize(stream));
    grad.verify(x);
    ids.verify(index);

    constexpr std::size_t chunk = 1024 * width;
    std::vector<Word> actual(chunk), expected(chunk);
    for (std::size_t pos = 0; pos < vocab * width; pos += chunk) {
      const auto n = std::min(chunk, vocab * width - pos);
      check(mcMemcpy(actual.data(), table.data() + offset + pos, n * sizeof(Word), mcMemcpyDeviceToHost));
      std::fill_n(expected.data(), n, 0);
      if (!pos)
        for (std::size_t j = 1; j < width; j += 2) expected[key * width + j] = 0x3f80;
      if (pos + n == vocab * width) {
        auto *last = expected.data() + n - width;
        std::fill_n(last, width, 0xc000);
        last[0] = 0x7f80;
        last[1] = 0xff80;
        last[2] = 0;
        last[3] = actual[n - width + 3];
        require((last[3] & 0x7fff) > 0x7f80, "NaN lost");
      }
      require(!std::memcmp(actual.data(), expected.data(), n * sizeof(Word)), "incorrect dense result");
    }
    for (std::size_t i = 0; i < 2; ++i) {
      Word guard;
      check(mcMemcpy(&guard, table.data() + i + (i < offset ? 0 : vocab * width), sizeof(guard), mcMemcpyDeviceToHost));
      require(guard == 0x5555, "out-of-bounds write");
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "pass the MACA device index");
  Device device(Device::Type::kMetax, std::stoi(argv[1]));
  check(mcSetDevice(device.index()));
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  exercise<std::int32_t>(registry, ctx, second.value);
  exercise<std::int64_t>(registry, ctx, second.value);
  std::cout << "METAX_EMBEDDING_DENSE_BACKWARD_PASS\n";
}
