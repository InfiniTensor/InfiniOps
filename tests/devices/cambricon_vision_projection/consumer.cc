// InternVL vision: one BF16 projection with transposed weights. Keep the
// ordinary dense and explicit permission routes distinct from broadcast Gemm.
#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <iostream>
#include <optional>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t depth = 1024, guard = 64;
constexpr Word poison = 0xdead;

void exercise(Device device, std::size_t batch, std::size_t tokens, std::size_t columns,
              bool broadcast) {
  const auto rows = batch * tokens;
  const auto shape = [&](std::size_t width) {
    return broadcast ? Tensor::Shape{batch, tokens, width} : Tensor::Shape{rows, width};
  };
  Buffer x((rows * depth + 2 * guard) * sizeof(Word));
  Buffer w((columns * depth + 2 * guard) * sizeof(Word));
  Buffer y((rows * columns + 2 * guard) * sizeof(Word));
  const auto input = [&](Word *p) { return Tensor(p, shape(depth), bf16, device); };
  const auto weight = [&](Word *p) {
    return Tensor(p, {depth, columns}, bf16, device, {1, depth});
  };
  const auto args = [&](std::size_t offset) -> Gemm::Args {
    return {input(static_cast<Word *>(x.data) + offset),
            weight(static_cast<Word *>(w.data) + offset),
            Tensor(static_cast<Word *>(y.data) + offset, shape(columns), bf16, device)};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  const Policy primary{std::string("pilot.cambricon.gemm.0:") + Gemm::hash};
  const Policy variant{"cambricon.cnnl.gemm.dense_bf16"};
  Gemm::Attrs attrs{};
  auto plan = registry.prepare<Gemm>(ctx, args(guard), attrs);
  require(plan.provider_id() == primary.provider_id, "expected CNNL Gemm");
  auto permission = attrs;
  permission.allow_reduced_precision_reduction = true;
  require(!registry.can_prepare<Gemm>(ctx, args(guard), attrs, variant),
          "variant accepted missing permission");
  require(bool(registry.can_prepare<Gemm>(ctx, args(guard), permission, variant)) == !broadcast,
          "unexpected variant layout support");
  auto restricted = permission;
  restricted.allow_split_k = false;
  require(!registry.can_prepare<Gemm>(ctx, args(guard), restricted, variant),
          "variant ignored split-K restriction");
  restricted.allow_reduced_precision_reduction = false;
  require(!registry.can_prepare<Gemm>(ctx, args(guard), restricted, primary),
          "primary ignored split-K restriction");

  auto full = attrs;
  full.full_fp32 = true;
  require(!registry.can_prepare<Gemm>(ctx, args(guard), full), "FullFp32 accepted BF16");
  std::optional<decltype(plan)> explicit_plan;
  if (!broadcast) {
    explicit_plan.emplace(registry.prepare<Gemm>(ctx, args(guard), permission, variant));
    require(explicit_plan->provider_id() == variant.provider_id, "wrong permission route");
  }

  for (unsigned pass : {0u, 1u}) {
    ctx.stream = pass ? second.value : first.value;
    const auto offset = guard + pass;
    auto live = args(offset);
    std::vector<Word> a(x.bytes / sizeof(Word), poison), b(w.bytes / sizeof(Word), poison);
    std::vector<Word> blank(y.bytes / sizeof(Word), poison), expected(blank);
    // All finite dot products are exactly representable in FP32. Different
    // columns and batches exercise the transpose and the final patch row.
    for (std::size_t j = 0; j < columns; ++j) {
      auto *col = b.data() + offset + j * depth;
      for (std::size_t k = 0; k < depth; ++k)
        col[k] = static_cast<Word>(0x3f00 + (31 * j + 17 * k + j / depth + pass) % 251);
      col[0] = col[511] = col[512] = 0x3f80;
    }
    for (std::size_t i = 0; i < rows; ++i) {
      auto *row = a.data() + offset + i * depth;
      std::fill_n(row, depth, Word{0});
      const auto lane = (i % tokens == tokens - 1) ? depth - 1 : (i * 29 + pass) % depth;
      const Word sign = i % 2 ? 0x8000 : 0;
      row[lane] = 0x3f80 | sign;
      if (i == 0) {
        // 1 + 2^-9 - 1. A BF16 intermediate across K can lose the small term.
        row[lane] = 0;
        row[0] = 0x3f80;
        row[511] = 0x3b00;
        row[512] = 0xbf80;
      }
      if (i == 1) row[lane] = 0x7f80;
      if (i == 2) row[lane] = 0xff80;
      if (i == 3) row[lane] = 0x7fc5;
      if (i == 4) row[lane] = 0x8000;
      for (std::size_t j = 0; j < columns; ++j) {
        Word value = b[offset + j * depth + lane] ^ sign;
        if (i == 0) value = 0x3b00;
        if (i >= 1 && i <= 3) value = row[lane];
        if (i == 4) value = 0;
        expected[offset + i * columns + j] = value;
      }
    }
    x.put(a);
    w.put(b);
    auto run = [&](auto &p, const auto &bound) {
      Buffer scratch(p.workspace_size_in_bytes());
      Context call(ctx);
      call.workspace = scratch.data;
      call.workspace_size_in_bytes = scratch.bytes;
      auto *out = static_cast<Word *>(y.data) + offset;
      require(!p.run_if_supported(call, {input(out), live.b, live.y}, bound), "input alias");
      require(!p.run_if_supported(call, {live.a, weight(out - 1), live.y}, bound),
              "partial weight alias");
      Tensor dense(static_cast<Word *>(w.data) + offset, {depth, columns}, bf16, device);
      require(!p.run_if_supported(call, {live.a, dense, live.y}, bound), "changed strides");
      auto changed = bound;
      changed.alpha = -1.f;
      require(!p.run_if_supported(call, live, changed), "changed scale");
      changed = bound;
      changed.allow_reduced_precision_reduction = !bound.allow_reduced_precision_reduction;
      require(!p.run_if_supported(call, live, changed), "changed reduction policy");
      y.put(blank);
      p.run(call, live, bound);
      check(cnrtQueueSync(static_cast<cnrtQueue_t>(call.stream)));
      require(x.get<Word>() == a && w.get<Word>() == b, "projection changed inputs");
      auto result = y.get<Word>();
      for (std::size_t j = 0; j < columns; ++j) {
        const Word v = result[offset + 3 * columns + j];
        require((v & 0x7fff) > 0x7f80, "NaN did not propagate");
        if (p.provider_id() == primary.provider_id) expected[offset + 3 * columns + j] = v;
      }
      require(result == expected, "BF16 projection or guard mismatch");
      std::cout << p.provider_id() << " B=" << batch << " T=" << tokens << " N=" << columns
                << " broadcast=" << broadcast << " offset=" << offset
                << " checked_words=" << result.size() << " workspace=" << scratch.bytes << '\n';
    };
    run(plan, attrs);
    if (explicit_plan) run(*explicit_plan, permission);
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  for (auto batch : {1, 2, 4}) {
    exercise(device, batch, 1025, 1024, false);
    exercise(device, batch, 1025, 3072, false);
    if (batch > 1) exercise(device, batch, 1025, 1024, true);
  }
  for (auto tokens : {1024, 1026}) exercise(device, 1, tokens, 1024, false);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
