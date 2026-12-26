#include "device.h"
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using KV = contracts::FlashAttnWithKvcache;
using Word = std::uint16_t;
const Device device(Device::Type::kCambricon, 0);
constexpr auto bf = DataType::kBFloat16;
constexpr auto i32 = DataType::kInt32;

template<class F> void reject(F action) {
  try {
    action();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("expected binding rejection");
}

void exercise(std::size_t page, std::size_t heads, std::size_t batch, bool enabled,
              std::size_t bound = 256) {
  constexpr std::size_t width = 128, groups = 8, blocks = 65;
  const auto cols = (bound + page - 1) / page, row = heads * width;
  const Tensor::Shape shape{batch, 1, heads, width}, cache{blocks, page, groups, width};
  const Tensor::Strides phbd{long(page * groups * width), long(width), long(page * width), 1};
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Buffer q((batch * row + 256) * 2), k((blocks * page * groups * width + 256) * 2);
  Buffer v(k.bytes), out(q.bytes), lengths(batch * 4), table(batch * cols * 4);
  auto args = [&](int offset, Buffer &dst, bool dense = false) {
    const auto layout = dense ? Tensor::Strides{long(page * groups * width), 1024, 128, 1} : phbd;
    KV::Args a{Tensor(static_cast<Word *>(q.data) + offset, shape, bf, device),
               Tensor(static_cast<Word *>(k.data) + offset, cache, bf, device, layout),
               Tensor(static_cast<Word *>(v.data) + offset, cache, bf, device, layout),
               Tensor(static_cast<Word *>(dst.data) + offset, shape, bf, device)};
    a.cache_seqlens.emplace(Tensor(lengths.data, {batch}, i32, device));
    a.block_table.emplace(Tensor(table.data, {batch, cols}, i32, device));
    return a;
  };
  KV::Attrs attrs{};
  attrs.logical_kv_upper_bound = bound;
  const auto &reg = sdk::global_registry();
  if (page != 16 && !enabled) {
    require(!reg.can_prepare<KV>(ctx, args(0, out), attrs), "unexpected page size");
    std::cout << "REJECT page=" << page << " heads=" << heads << '\n';
    return;
  }
  auto plan = reg.prepare<KV>(ctx, args(0, out), attrs);
  require(plan.provider_id() == std::string("cambricon.cnnl.flash_attn_with_kvcache:") + KV::hash,
          "expected CNNL");
  std::cout << "CASE " << page << " " << heads << " " << batch << " bound=" << bound
            << " " << plan.provider_id()
            << " workspace=" << plan.workspace_size_in_bytes() << std::endl;
  Buffer ws(plan.workspace_size_in_bytes());
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  require(!reg.can_prepare<KV>(ctx, args(0, out, true), attrs), "unexpected PBHD");
  Context no_stream(device);
  require(!reg.can_prepare<KV>(no_stream, args(0, out), attrs), "missing stream");
  for (int pass = 0; pass < 2; ++pass) {
    const int offset = pass * 128;
    std::vector<Word> query(q.bytes / 2, 0), keys(k.bytes / 2, 0);
    std::vector<Word> values(v.bytes / 2, 0x7fc1), expected(out.bytes / 2, 0xdead);
    std::vector<int> lens(batch), ids(batch * cols, -1);
    out.put(expected);
    // The last token has score 128^2/sqrt(128), all previous scores are zero.
    // Its weight rounds to one and all other weights underflow to zero.
    for (std::size_t b = 0; b < batch; ++b) {
      const int count = page == 32 && b == 1 ? 0 :
          (pass ? int(bound) : std::min(33 + int(b), int(bound)));
      lens[b] = count;
      for (int t = 0; t < count; ++t) {
        const auto index = b * cols + t / page;
        const auto p = ids[index] = int((index * 11 + 3 + pass) % blocks);
        for (std::size_t g = 0; g < groups; ++g) {
          const auto base = offset + ((p * groups + g) * page + t % page) * width;
          if (t == count - 1) keys[base] = 0x4300;
          for (std::size_t d = 0; d < width; ++d)
            values[base + d] = Word(0x3800 + 128 * (t % 8) + 8 * g + d % 8);
        }
      }
      for (std::size_t h = 0; h < heads; ++h) {
        const auto base = offset + b * row + h * width;
        query[base] = 0x4300;
        for (std::size_t d = 0; d < width; ++d)
          expected[base + d] = count ? Word(0x3800 + 128 * ((count - 1) % 8) +
                                            8 * (h / (heads / groups)) + d % 8) : 0;
      }
    }
    q.put(query);
    k.put(keys);
    v.put(values);
    lengths.put(lens);
    table.put(ids);
    ctx.stream = pass ? second.value : first.value;
    plan.run(ctx, args(offset, out));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(out.get<Word>() == expected, "wrong decode or guard");
    require(q.get<Word>() == query && k.get<Word>() == keys && v.get<Word>() == values &&
            lengths.get<int>() == lens && table.get<int>() == ids, "modified input");
  }
  reject([&] { plan.run(ctx, args(0, q)); });
  if (page == 32) {
    ctx.workspace = k.data;
    reject([&] { plan.run(ctx, args(0, out)); });
    ctx.workspace = ws.data;
    --ctx.workspace_size_in_bytes;
    reject([&] { plan.run(ctx, args(0, out)); });
  }
}
} // namespace

int main(int argc, char **) try {
  cambricon_test::use_isolated_card();
  exercise(16, 16, 1, false);
  exercise(32, 16, 1, argc == 1);
  exercise(32, 40, 2, argc == 1);
  // Probe the eager first decode (23 + 1), the last slot and page crossing.
  exercise(32, 16, 1, argc == 1, 24);
  exercise(32, 40, 2, argc == 1, 32);
  exercise(32, 16, 1, argc == 1, 33);
  exercise(64, 16, 1, false);
  std::cout << "PASS\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
