#include "device.h"
#include <infini/ops/contracts/embedding_dense_backward.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::EmbeddingDenseBackward;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0x5555;

// The noncompact FP32 provider is the reduction-order oracle. Compare
// finite values by bits after a single round-to-nearest-even conversion.
Word narrow(std::uint32_t bits) {
  return static_cast<Word>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template <class Index>
void exercise(Context ctx, cnrtQueue_t other, std::size_t count, int padding,
              std::size_t vocab = 65536, std::size_t width = 4096) {
  const auto &registry = sdk::global_registry();
  const auto device = ctx.device;
  const auto dtype = sizeof(Index) == 4 ? DataType::kInt32 : DataType::kInt64;
  const Op::Attrs attrs{padding, false};
  Buffer grad((count * width + 2) * sizeof(Word)), indices((count + 2) * sizeof(Index));
  Buffer table((vocab * width + 2) * sizeof(Word));
  Buffer wide_grad(count * width * sizeof(float)), wide_table(vocab * width * sizeof(float));
  auto args = [&](std::size_t off) {
    return Op::Args{Tensor(static_cast<Word *>(grad.data) + off, {count, width}, bf16, device),
                    Tensor(static_cast<Index *>(indices.data) + off, {count}, dtype, device),
                    Tensor(static_cast<Word *>(table.data) + off, {vocab, width}, bf16, device)};
  };
  auto no_queue = ctx;
  no_queue.stream = nullptr;
  require(!registry.can_prepare<Op>(no_queue, args(0), attrs), "missing queue");
  const Tensor transposed(grad.data, {count, width}, bf16, device, {1, static_cast<std::int64_t>(count)});
  require(!registry.can_prepare<Op>(ctx, {transposed, args(0).indices, args(0).grad_weight}, attrs),
          "strided gradient");
  constexpr auto opt = "INFINIOPS_EXPERIMENTAL_BF16_EMBEDDING";
  const bool experimental = width == 5120 || vocab < 65536;
  if (experimental) {
    require(setenv(opt, "10", 1) == 0, "set malformed opt-in");
    auto dense = registry.prepare<Op>(ctx, args(0), attrs);
    require(dense.workspace_size_in_bytes() >= wide_table.bytes, "unrequested compact table");
    require(setenv(opt, "1", 1) == 0, "enable experimental tables");
  }
  auto plan = registry.prepare<Op>(ctx, args(0), attrs);
  // A prepared plan must retain its scratch layout across executions.
  if (experimental) require(unsetenv(opt) == 0, "clear opt-in");
  require(plan.provider_id() == std::string("cambricon.cnnl.embedding_dense_backward:") + Op::hash,
          "unexpected provider");
  require(plan.workspace_size_in_bytes() < wide_table.bytes, "dense FP32 scratch");
  require(!registry.can_prepare<Op>(ctx, args(0), {padding, true}), "frequency scaling");
  const auto queue = static_cast<cnrtQueue_t>(ctx.stream);
  Buffer scratch(plan.workspace_size_in_bytes());
  for (std::size_t off : {0u, 1u}) {
    ctx.stream = off ? other : queue;
    const auto stream = static_cast<cnrtQueue_t>(ctx.stream);
    const auto a = args(off);
    ctx.workspace = scratch.data;
    ctx.workspace_size_in_bytes = scratch.bytes;
    auto rejected = [&](const Tensor &g, const Tensor &i) {
      return !plan.run_if_supported(ctx, {g, i, a.grad_weight}, attrs);
    };
    auto *out = static_cast<Word *>(table.data) + off;
    require(rejected(Tensor(out, {count, width}, bf16, device), a.indices), "exact alias");
    require(rejected(Tensor(out + 4, {count, width}, bf16, device), a.indices), "partial alias");
    require(rejected(a.grad_output, Tensor(table.data, {count}, dtype, device)), "index alias");
    require(rejected(Tensor(static_cast<char *>(grad.data) + 1, {count, width}, bf16, device),
                     a.indices), "unaligned BF16");
    require(rejected(a.grad_output, Tensor(static_cast<char *>(indices.data) + 1,
                                         {count}, dtype, device)), "unaligned index");
    auto short_ctx = ctx;
    --short_ctx.workspace_size_in_bytes;
    require(!plan.run_if_supported(short_ctx, a, attrs), "short workspace");
    for (auto ptr : {table.data, grad.data, indices.data, static_cast<void *>(
                        static_cast<char *>(scratch.data) + 1)}) {
      auto bad = ctx;
      bad.workspace = ptr;
      bool threw = false;
      try { plan.run(bad, a); } catch (const std::invalid_argument &) { threw = true; }
      require(threw, "overlapping or misaligned scratch");
    }

    std::mt19937 rng(193 + off);
    std::vector<Index> ids(count + 2, 0);
    std::vector<Word> host(count * width + 2, guard);
    std::vector<std::uint32_t> wide(count * width);
    std::vector<bool> hit(vocab);
    for (std::size_t t = 0; t < count; ++t) {
      // Interleave repeated keys on both sides of the padding index.
      const Index key = t == 1 ? vocab - 1 : t == 2 ? 42 : rng() % 23;
      ids[t + off] = key;
      if (key != padding) hit[key] = true;
      for (std::size_t j = 0; j < width; ++j) {
        Word bits = (rng() & 0x8000u) | (rng() % 0x7f80u);
        if (key == padding) bits = 0x7fc1;
        if (key == 42) {
          constexpr Word special[] = {0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1, 0xff81};
          bits = special[j % 8];
        }
        host[t * width + j + off] = bits;
        wide[t * width + j] = std::uint32_t(bits) << 16;
      }
    }
    grad.put(host);
    wide_grad.put(wide);
    check(cnrtMemsetAsync(table.data, 0x55, table.bytes, stream));
    check(cnrtQueueSync(stream));
    const auto saved = ids[off];
    for (Index bad : {Index(-1), Index(vocab), std::numeric_limits<Index>::max(),
                      static_cast<Index>(sizeof(Index) == 8 ? (1LL << 32) + 1 : vocab + 1)}) {
      ids[off] = bad;
      indices.put(ids);
      bool threw = false;
      try { plan.run(ctx, a); } catch (const std::out_of_range &) { threw = true; }
      require(threw, "invalid index accepted");
      Word first = 0;
      check(cnrtMemcpy(&first, out, sizeof(first), cnrtMemcpyDevToHost));
      require(first == guard, "table cleared before validation");
    }
    ids[off] = saved;
    indices.put(ids);

    Op::Args ref{Tensor(wide_grad.data, {count, width}, DataType::kFloat32, device), a.indices,
                 Tensor(wide_table.data, {vocab, width}, DataType::kFloat32, device)};
    auto oracle = registry.prepare<Op>(ctx, ref, attrs);
    Buffer space(oracle.workspace_size_in_bytes());
    auto full = ctx;
    full.workspace = space.data;
    full.workspace_size_in_bytes = space.bytes;
    oracle.run(full, ref);
    plan.run(ctx, a);
    check(cnrtQueueSync(stream));
    require(indices.get<Index>() == ids && grad.get<Word>() == host, "input modified");

    std::vector<Word> chunk(512 * width);
    std::vector<std::uint32_t> row(width);
    for (std::size_t start = 0; start < vocab; start += 512) {
      const auto end = std::min(vocab, start + 512);
      check(cnrtMemcpy(chunk.data(), out + start * width, (end - start) * width * sizeof(Word),
                       cnrtMemcpyDevToHost));
      for (std::size_t r = start; r < end; ++r) {
        const auto *got = chunk.data() + (r - start) * width;
        if (!hit[r]) {
          require(std::all_of(got, got + width, [](Word x) { return x == 0; }), "stale row");
          continue;
        }
        check(cnrtMemcpy(row.data(), static_cast<std::uint32_t *>(wide_table.data) + r * width,
                         width * sizeof(float), cnrtMemcpyDevToHost));
        for (std::size_t j = 0; j < width; ++j) {
          if ((row[j] & 0x7fffffffu) > 0x7f800000u)
            require((got[j] & 0x7fff) > 0x7f80, "NaN lost");
          else
            require(got[j] == narrow(row[j]), "wrong reduction order or rounding");
        }
      }
    }
    for (std::size_t i : {0u, 1u}) {
      Word value = 0;
      auto *ptr = static_cast<Word *>(table.data) + i + (i < off ? 0 : vocab * width);
      check(cnrtMemcpy(&value, ptr, sizeof(value), cnrtMemcpyDevToHost));
      require(value == guard, "output overrun");
    }
    std::cout << "PASS tokens=" << count << " index_bytes=" << sizeof(Index)
              << " vocab=" << vocab << " width=" << width
              << " offset=" << off << " padding=" << padding << std::endl;
  }
}
} // namespace

int main() {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, other;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  exercise<std::int64_t>(ctx, other.value, 315, 0);
  exercise<std::int32_t>(ctx, other.value, 403, 11);
  exercise<std::int64_t>(ctx, other.value, 1024, -1);
  exercise<std::int64_t>(ctx, other.value, 759, 0, 32002, 4096);
  exercise<std::int32_t>(ctx, other.value, 325, 11, 248320, 5120);
}
